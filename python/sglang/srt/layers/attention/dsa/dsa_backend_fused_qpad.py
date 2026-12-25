from __future__ import annotations

from typing import TYPE_CHECKING, Optional, Tuple

import torch

from sglang.kernels.ops.attention.utils import concat_mla_absorb_q_general
from sglang.srt.batch_invariant_ops import is_batch_invariant_mode_enabled
from sglang.srt.layers.attention.dsa.dsa_topk_backend import TopkTransformMethod
from sglang.srt.layers.attention.dsa.h20_sink_route import (
    forward_h20_sink_small_heads,
    use_h20_sink_route,
)
from sglang.srt.runtime_context import get_exec, get_parallel
from sglang.srt.utils import is_cuda, is_hip

if TYPE_CHECKING:
    from sglang.srt.model_executor.forward_batch_info import ForwardBatch

_is_cuda = is_cuda()
_is_hip = is_hip()


class DeepseekSparseAttnBackendFusedQPadMixin:
    """Prepare and consume head-padded queries for sparse FlashMLA."""

    _sparse_q_pad_in_place: bool = False
    _fused_mla_q_stash: Optional[Tuple[int, int, int, int, torch.Tensor]] = None

    def _init_sparse_q_pad_buffers(self, model: Optional[torch.nn.Module]) -> None:
        from sglang.srt.layers.radix_attention import RadixAttention

        self._sink_pad_cache: dict[tuple[int, int], torch.Tensor] = {}
        head_dim = self.kv_lora_rank + self.qk_rope_head_dim
        self._sparse_q_pad_in_place = (
            _is_cuda
            and not get_exec().overlap.enable_two_batch_overlap
            and self.token_to_kv_pool.dtype == torch.bfloat16
            and head_dim in (512, 576)
        )
        self._sparse_q_pad_head_nums: tuple[int, ...] = (
            tuple(
                sorted(
                    {
                        m.tp_q_head_num
                        for m in model.modules()
                        if isinstance(m, RadixAttention)
                        and 0 < m.tp_q_head_num < 64
                        and m.head_dim == head_dim
                    }
                )
            )
            if self._sparse_q_pad_in_place
            and model is not None
            and callable(getattr(model, "modules", None))
            else ()
        )
        self._sparse_q_pad_graph: dict[tuple[int, int, int], torch.Tensor] = {}
        self._sparse_q_pad_eager: dict[tuple[int, int, int], torch.Tensor] = {}
        self._sparse_q_pad_retained: list[torch.Tensor] = []
        self._fused_mla_q_stash = None

    def _init_sparse_q_pad_graph(self, max_num_tokens: int) -> None:
        if self._sparse_q_pad_in_place:
            head_dim = self.kv_lora_rank + self.qk_rope_head_dim
            req_pad = (
                64
                if self.sparse_prefill_small_heads
                else self.flashmla_sparse_head_padding
            )
            for h in self._sparse_q_pad_head_nums:
                if h % req_pad != 0:
                    key = (h, req_pad, head_dim)
                    prev = self._sparse_q_pad_graph.get(key)
                    if prev is None or prev.shape[0] < max_num_tokens:
                        if prev is not None:
                            self._sparse_q_pad_retained.append(prev)
                        self._sparse_q_pad_graph[key] = torch.zeros(
                            (max_num_tokens, req_pad, head_dim),
                            dtype=torch.bfloat16,
                            device=self.device,
                        )

    def _acquire_sparse_q_pad_buffer(
        self,
        num_tokens: int,
        num_heads: int,
        required_padding: int,
        head_dim: int,
        q_dtype: torch.dtype,
        device: torch.device,
    ) -> torch.Tensor:
        if self._sparse_q_pad_in_place and q_dtype == torch.bfloat16:
            key = (num_heads, required_padding, head_dim)
            buf = self._sparse_q_pad_graph.get(key)
            if buf is None or buf.shape[0] < num_tokens:
                if torch.cuda.is_current_stream_capturing():
                    return torch.zeros(
                        (num_tokens, required_padding, head_dim),
                        dtype=q_dtype,
                        device=device,
                    )
                buf = self._sparse_q_pad_eager.get(key)
                if buf is None or buf.shape[0] < num_tokens:
                    buf = torch.zeros(
                        (num_tokens, required_padding, head_dim),
                        dtype=q_dtype,
                        device=device,
                    )
                    self._sparse_q_pad_eager[key] = buf
                return buf[:num_tokens]
            return buf[:num_tokens]
        return torch.zeros(
            (num_tokens, required_padding, head_dim),
            dtype=q_dtype,
            device=device,
        )

    def try_fused_mla_rope_kv_qpad(
        self,
        attn_module,
        positions: torch.Tensor,
        q_nope: Optional[torch.Tensor],
        q_pe: Optional[torch.Tensor],
        k_nope: Optional[torch.Tensor],
        k_pe: Optional[torch.Tensor],
        forward_batch: ForwardBatch,
        topk_indices: Optional[torch.Tensor],
    ) -> bool:
        if (
            not _is_cuda
            or _is_hip
            or not self._sparse_q_pad_in_place
            or self._q8kv8_born_q_tbo
            or self.hisparse_coordinator is not None
            or self.use_mha
            or self.dsa_shards_index_k
            or self.dsa_index_kpool > 1
            or self.dsa_decode_impl != "flashmla_sparse"
            or not self.use_fused_topk
            or topk_indices is None
            or (self.runner_ids is not None and self.runner_ids.is_translating)
            or self._is_in_breakable_cuda_graph()
            or self._is_in_tc_piecewise_cuda_graph()
            or getattr(self.forward_metadata, "dcp_gathered_prefill", False)
            or is_batch_invariant_mode_enabled()
            or torch.compiler.is_compiling()
        ):
            return False
        mode = forward_batch.forward_mode
        if not (
            mode.is_decode_or_idle()
            or mode.is_target_verify()
            or mode.is_draft_extend_v2()
        ):
            return False
        if (
            not mode.is_decode_or_idle()
            and self.get_topk_transform_method(mode) == TopkTransformMethod.RAGGED
        ):
            return False
        if not attn_module.save_kv_cache or attn_module._kv_cache_saved_early:
            return False
        if (
            q_nope is None
            or q_pe is None
            or k_nope is None
            or k_pe is None
            or positions.ndim != 1
            or not positions.is_contiguous()
            or positions.dtype not in (torch.int32, torch.int64)
        ):
            return False
        if (
            q_nope.ndim != 3
            or q_pe.ndim != 3
            or k_nope.ndim != 3
            or k_pe.ndim != 3
            or q_nope.dtype != torch.bfloat16
            or q_pe.dtype != torch.bfloat16
            or k_nope.dtype != torch.bfloat16
            or k_pe.dtype != torch.bfloat16
        ):
            return False
        num_tokens, num_heads, nope_dim = q_nope.shape
        if (
            num_tokens == 0
            or nope_dim != 512
            or q_pe.shape != (num_tokens, num_heads, 64)
            or k_nope.shape != (num_tokens, 1, 512)
            or k_pe.shape != (num_tokens, 1, 64)
            or positions.shape[0] != num_tokens
            or topk_indices.ndim != 2
            or topk_indices.shape[0] != num_tokens
            or q_nope.stride(-1) != 1
            or q_pe.stride(-1) != 1
            or k_nope.stride(-1) != 1
            or k_pe.stride(-1) != 1
        ):
            return False
        if (
            q_nope.data_ptr() % 16 != 0
            or q_pe.data_ptr() % 16 != 0
            or k_nope.data_ptr() % 16 != 0
            or k_pe.data_ptr() % 16 != 0
            or q_nope.stride(0) % 8 != 0
            or q_nope.stride(1) % 8 != 0
            or q_pe.stride(0) % 8 != 0
            or q_pe.stride(1) % 8 != 0
            or k_nope.stride(0) % 8 != 0
            or k_pe.stride(0) % 8 != 0
        ):
            return False

        from sglang.kernels.ops.attention.mla_fused_prep import (
            fused_mla_rope64_kv512_qpad,
            mla_fused_prep_ready,
        )
        from sglang.srt.layers.rotary_embedding.base import RotaryEmbedding

        if not mla_fused_prep_ready():
            return False
        rotary = attn_module.rotary_emb
        rope_mod = getattr(rotary, "rope", rotary)
        if (
            type(rope_mod) is not RotaryEmbedding
            or getattr(rope_mod, "_force_native", False)
            or rope_mod.use_fallback_kernel
            or rope_mod.is_neox_style
            or rope_mod.head_size != 64
            or rope_mod.rotary_dim != 64
            or rope_mod.cos_sin_cache.dtype != torch.float32
        ):
            return False

        layer = attn_module.attn_mqa
        if (
            layer.tp_q_head_num != num_heads
            or layer.head_dim != 576
            or layer.v_head_dim != 512
        ):
            return False
        kv_layer = self.kv_layers.layer(layer.layer_id)
        pool = kv_layer.view
        if (
            not kv_layer.plain
            or not getattr(pool, "supports_external_mla_kv_write", False)
            or pool.dsa_kv_cache_store_fp8
            or pool.fp8_cast_on_write
            or pool.rocm_fp8_cast_on_write
            or pool.mla_seg_page_layout
            or pool.dtype != torch.bfloat16
            or pool.store_dtype != torch.bfloat16
            or (
                not pool.write_loc_is_dcp_resolved
                and not pool.dcp_replicated
                and get_parallel().attn_dcp_size > 1
            )
        ):
            return False

        from sglang.srt.mem_cache.memory_pool import KVWriteLoc, unwrap_write_loc
        from sglang.srt.utils.async_probe import maybe_detect_oob

        loc_info = KVWriteLoc.for_layer(forward_batch, layer)
        loc, _, _ = unwrap_write_loc(loc_info)
        if (
            loc.ndim != 1
            or loc.shape[0] != num_tokens
            or not loc.is_contiguous()
            or loc.dtype not in (torch.int32, torch.int64)
        ):
            return False
        dst_buffer = pool.kv_buffer[layer.layer_id - pool.start_layer]
        attn_sink = getattr(attn_module, "learnable_sink_param", None)
        if mode.is_decode_or_idle() and self._use_triton_sink_decode(
            q_nope, dst_buffer, topk_indices, attn_sink
        ):
            return False

        head_dim = 576
        topk_w = topk_indices.shape[-1]
        use_small_heads = (
            self.sparse_prefill_small_heads
            and 0 < num_heads <= 32
            and layer.v_head_dim == 512
            and topk_w >= 128
            and topk_w % 64 == 0
        )
        required_padding = 64 if use_small_heads else self.flashmla_sparse_head_padding
        need_padding = num_heads % required_padding != 0
        if need_padding and not (use_small_heads or required_padding % num_heads == 0):
            return False

        maybe_detect_oob(
            loc, 0, pool.size + pool.page_size, "fused_mla_rope64_kv512_qpad"
        )
        if need_padding:
            q_full = self._acquire_sparse_q_pad_buffer(
                num_tokens,
                num_heads,
                required_padding,
                head_dim,
                torch.bfloat16,
                q_nope.device,
            )
            q_dst = q_full[:, :num_heads, :]
            padded_heads = required_padding
        else:
            q_full = torch.empty(
                (num_tokens, num_heads, head_dim),
                dtype=torch.bfloat16,
                device=q_nope.device,
            )
            q_dst = q_full
            padded_heads = num_heads

        fused_mla_rope64_kv512_qpad(
            q_nope,
            q_pe,
            k_nope,
            k_pe,
            rope_mod.cos_sin_cache,
            positions,
            loc,
            q_dst,
            dst_buffer,
            reserved_skip_index=0,
        )
        attn_module._kv_cache_saved_early = True
        self._fused_mla_q_stash = (
            num_tokens,
            num_heads,
            padded_heads,
            layer.layer_id,
            q_full,
        )
        return True

    def _forward_flashmla_sparse(
        self,
        q_all: torch.Tensor,
        kv_cache: torch.Tensor,
        v_head_dim: int,
        page_table_1: torch.Tensor,
        sm_scale: float,
        topk_length: Optional[torch.Tensor] = None,
        attn_sink: Optional[torch.Tensor] = None,
        allow_small_heads: bool = False,
        q_parts: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        layer_id: Optional[int] = None,
    ) -> torch.Tensor:
        """`q_parts` (q_nope, q_rope) replaces `q_all`: the concatenation is then
        written straight into the head-padded query when padding is needed."""
        stash = self._fused_mla_q_stash
        self._fused_mla_q_stash = None
        # FlashMLA requires a supported query-head tile; TP can leave fewer heads.
        if q_parts is not None:
            num_tokens, num_heads = q_parts[0].shape[:2]
            head_dim = q_parts[0].shape[-1] + q_parts[1].shape[-1]
            q_dtype = q_parts[0].dtype
        else:
            num_tokens, num_heads, head_dim = q_all.shape
            q_dtype = q_all.dtype
        # A stashed q (fused rope/KV/q-pad prep, SM100+) is already roped and
        # padded for FlashMLA; the H20 route only takes calls without one.
        if (
            self._h20_sink_route
            and stash is None
            and use_h20_sink_route(
                num_heads=num_heads,
                head_dim=head_dim,
                v_head_dim=v_head_dim,
                q_dtype=q_dtype,
                kv_dtype=kv_cache.dtype,
                attn_sink=attn_sink,
            )
        ):
            return forward_h20_sink_small_heads(
                self,
                q_all=q_all,
                q_parts=q_parts,
                kv_cache=kv_cache,
                v_head_dim=v_head_dim,
                page_table_1=page_table_1,
                sm_scale=sm_scale,
                topk_length=topk_length,
                attn_sink=attn_sink,
            )
        use_small_heads = (
            allow_small_heads
            and self.sparse_prefill_small_heads
            and 0 < num_heads <= 32
            and head_dim in (512, 576)
            and kv_cache.dtype == torch.bfloat16
            and q_dtype == torch.bfloat16
            and v_head_dim == 512
            and page_table_1.shape[-1] >= 128
            and page_table_1.shape[-1] % 64 == 0
        )

        # The compact kernel computes 8 or 32 heads out of a Q64 tile.
        active_heads = 8 if num_heads <= 8 else 32
        required_padding = 64 if use_small_heads else self.flashmla_sparse_head_padding
        need_padding = num_heads % required_padding != 0
        target_heads = required_padding if need_padding else num_heads

        if (
            stash is not None
            and layer_id is not None
            and stash[:4] == (num_tokens, num_heads, target_heads, layer_id)
        ):
            q_input = stash[4]
        elif need_padding:
            assert use_small_heads or required_padding % num_heads == 0, (
                f"num_heads {num_heads} cannot be padded to {required_padding}. "
                f"TP size may be too large for this model."
            )

            device = (q_parts[0] if q_parts is not None else q_all).device
            q_padded = self._acquire_sparse_q_pad_buffer(
                num_tokens,
                num_heads,
                required_padding,
                head_dim,
                q_dtype,
                device,
            )
            if q_parts is not None:
                concat_mla_absorb_q_general(*q_parts, out=q_padded[:, :num_heads, :])
            else:
                q_padded[:, :num_heads, :] = q_all
            q_input = q_padded
        else:
            if q_parts is not None:
                q_all = concat_mla_absorb_q_general(*q_parts)
            q_input = q_all

        sink_input = attn_sink
        if need_padding and attn_sink is not None:
            key = (attn_sink.data_ptr(), required_padding)
            sink_input = self._sink_pad_cache.get(key)
            if sink_input is None:
                sink_input = attn_sink.new_zeros(required_padding)
                self._sink_pad_cache[key] = sink_input
            sink_input[:num_heads].copy_(attn_sink)

        # indices shape must be (s_q, h_kv=1, topk), keep h_kv=1 unchanged
        indices_input = page_table_1.unsqueeze(1)

        # topk_length is the per-row count of valid indices
        # (`dsa_cache_seqlens_int32` = seqlens clipped to `index_topk`). Rows
        # whose context is shorter than `index_topk` have their indices
        # tail-padded with -1; passing the valid length lets the kernel skip
        # the padded tail instead of scanning the full topk width. The output
        # is unchanged: the kernel masks -1 indices either way.
        if topk_length is not None and topk_length.shape[0] != num_tokens:
            # Metadata rows are expected to match q rows (the DP/CP padding
            # helpers keep them aligned); fall back to full-width compute if
            # they ever diverge.
            topk_length = None
        if (
            topk_length is not None
            and self.dsa_index_topk is not None
            and page_table_1.shape[-1] < self.dsa_index_topk
        ):
            # A narrower selection (e.g. a sliding window) holds at most its
            # width of valid indices; don't scan past it.
            topk_length = topk_length.clamp(max=page_table_1.shape[-1])

        if use_small_heads:
            o, _, _ = self._call_flash_mla_sparse_fwd_small_heads(
                q_input,
                kv_cache,
                indices_input,
                sm_scale,
                active_heads,
                sink_input,
                topk_length,
            )
        else:
            o, _, _ = self._call_flash_mla_sparse_fwd(
                q=q_input,
                kv=kv_cache,
                indices=indices_input,
                sm_scale=sm_scale,
                d_v=v_head_dim,
                attn_sink=sink_input,
                topk_length=topk_length,
            )

        # Trim output back to original num_heads if we padded
        if need_padding:
            o = o[:, :num_heads, :]

        return o
