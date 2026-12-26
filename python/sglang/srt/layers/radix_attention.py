# Copyright 2023-2024 SGLang Team
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
"""Radix attention."""

from __future__ import annotations

from enum import Enum
from typing import TYPE_CHECKING, Optional

import torch
from torch import nn

from sglang.kernels.fused_op import get_fused_op_backend
from sglang.srt.layers.attention.graph_utils import (
    _attention_on_real_rows,
    _zero_padded_tokens,
    allocate_attention_outputs,
    attention_input_scope,
    attention_output_tokens,
    attention_query_tokens,
    padded_extend_real_tokens,
)
from sglang.srt.model_executor.forward_context import (
    get_attn_backend,
)
from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph import (
    eager_on_graph,
    is_in_breakable_cuda_graph,
)
from sglang.srt.model_executor.runner_utils.forward_batch import get_forward_batch
from sglang.srt.model_executor.runner_utils.prefill_graph import (
    get_prefill_raw_num_tokens,
    is_in_full_prefill_graph,
    is_in_prefill_graph_scope,
    note_prefill_attention_break,
    restore_prefill_attention_state,
)

if TYPE_CHECKING:
    from sglang.srt.layers.quantization.base_config import QuantizationConfig
    from sglang.srt.model_executor.forward_batch_info import ForwardBatch


class AttentionType(Enum):
    """String-valued attention types, compatible with torch.compile."""

    DECODER = "decoder"
    DECODER_BIDIRECTIONAL = "decoder_bidirectional"
    ENCODER_ONLY = "encoder_only"


def init_tp_attention_heads(
    layer: nn.Module, num_heads: int, num_kv_heads: int, tp_size: int
) -> None:
    """Partition attention heads across TP ranks, replicating KV heads when needed."""
    layer.total_num_heads = num_heads
    assert layer.total_num_heads % tp_size == 0
    layer.num_heads = layer.total_num_heads // tp_size
    layer.total_num_kv_heads = num_kv_heads
    if layer.total_num_kv_heads >= tp_size:
        assert layer.total_num_kv_heads % tp_size == 0
    else:
        assert tp_size % layer.total_num_kv_heads == 0
    layer.num_kv_heads = max(1, layer.total_num_kv_heads // tp_size)


def _note_attention_break(layer: RadixAttention, *_args, **_kwargs) -> None:
    note_prefill_attention_break(layer, get_forward_batch())


class RadixAttention(nn.Module):
    def __init__(
        self,
        num_heads: int,
        head_dim: int,
        scaling: float,
        num_kv_heads: int,
        layer_id: int,
        logit_cap: float = 0.0,
        v_head_dim: int = -1,
        sliding_window_size: int = -1,
        is_cross_attention: bool = False,
        pos_encoding_mode: str = "NONE",
        logit_capping_method: str = "tanh",
        quant_config: Optional[QuantizationConfig] = None,
        attn_type: AttentionType = AttentionType.DECODER,
        use_irope: bool = False,
        prefix: str = "",
        use_prefill_attention_wrapper: bool = True,
        graph_layer_id: Optional[int] = None,
        out_dtype: Optional[torch.dtype] = None,
        num_splits: Optional[int] = None,
        pack_gqa: Optional[bool] = None,
        window_anchor_at_start: bool = False,
        strided_lse: bool = False,
        is_nope_layer: bool = False,
        rotary_emb: Optional[nn.Module] = None,
        allow_fused_kv_store: bool = True,
        rope_output_dtype: Optional[torch.dtype] = None,
        q_norm: Optional[nn.Module] = None,
        k_norm: Optional[nn.Module] = None,
    ):
        super().__init__()
        self.set_rope(
            rotary_emb,
            allow_fused_kv_store=allow_fused_kv_store,
            rope_output_dtype=rope_output_dtype,
        )
        self.set_qk_norm(q_norm, k_norm)
        self.tp_q_head_num = num_heads
        self.tp_k_head_num = num_kv_heads
        self.tp_v_head_num = num_kv_heads
        self.head_dim = head_dim
        self.qk_head_dim = head_dim
        self.v_head_dim = v_head_dim if v_head_dim != -1 else head_dim
        self.scaling = scaling
        self.out_dtype = out_dtype
        self.num_splits = num_splits
        self.pack_gqa = pack_gqa
        self.window_anchor_at_start = window_anchor_at_start
        self.strided_lse = strided_lse
        self.layer_id = layer_id
        self._graph_layer_id = graph_layer_id
        self.logit_cap = logit_cap
        self.sliding_window_size = sliding_window_size or -1
        self.is_cross_attention = is_cross_attention
        self.use_irope = use_irope
        self.use_prefill_attention_wrapper = use_prefill_attention_wrapper
        self.k_scale = None
        self.v_scale = None
        self.k_scale_float = None
        self.v_scale_float = None
        self.q_scale_float = None
        self.idx_q_scale_float = None
        self.idx_k_scale_float = None
        self.idx_v_scale_float = None
        self.quant_method = None

        if quant_config is not None:
            self.quant_method = quant_config.get_quant_method(self, prefix=prefix)
        if self.quant_method is not None:
            self.quant_method.create_weights(self)
        self.attn_type = attn_type

        self.pos_encoding_mode = pos_encoding_mode
        self.logit_capping_method = logit_capping_method
        self.xai_temperature_len = -1
        # MLA layer without RoPE dims: its q_rope is all zeros.
        self.is_nope_layer = is_nope_layer

    def set_rope(
        self,
        rotary_emb: Optional[nn.Module],
        *,
        allow_fused_kv_store: bool = True,
        rope_output_dtype: Optional[torch.dtype] = None,
    ) -> None:
        """The RoPE forward() applies to q and k when given positions.

        allow_fused_kv_store=False keeps the K/V store out of the RoPE kernel;
        rope_output_dtype casts q and k after RoPE.
        """
        # Unregistered: the model owns the RoPE module and its state_dict entries.
        object.__setattr__(self, "rotary_emb", rotary_emb)
        self.allow_fused_kv_store = allow_fused_kv_store
        self.rope_output_dtype = rope_output_dtype

    def set_qk_norm(
        self,
        q_norm: Optional[nn.Module],
        k_norm: Optional[nn.Module],
    ) -> None:
        """Optional per-head Q/K RMSNorm modules to fuse with RoPE and KV-cache store.

        Unregistered: the owning attention module retains the state_dict entries.
        """
        object.__setattr__(self, "q_norm", q_norm)
        object.__setattr__(self, "k_norm", k_norm)

    @property
    def graph_layer_id(self) -> int:
        # Shared KV cache does not make two decoder layers the same graph layer.
        return self.layer_id if self._graph_layer_id is None else self._graph_layer_id

    @staticmethod
    def _is_tensor_aligned(t: torch.Tensor, align_bytes: int) -> bool:
        if align_bytes <= 1:
            return True
        if torch._subclasses.fake_tensor.is_fake(t):
            return (t.storage_offset() * t.element_size()) % align_bytes == 0
        return t.data_ptr() % align_bytes == 0

    @classmethod
    def _can_view_heads_3d(
        cls,
        t: torch.Tensor,
        batch_size: int,
        head_dim: int,
        min_align: int,
        *,
        require_non_overlapping_rows: bool = True,
    ) -> bool:
        if t.ndim == 2:
            if (
                t.shape[0] != batch_size
                or t.shape[1] <= 0
                or t.shape[1] % head_dim != 0
                or t.stride(1) != 1
            ):
                return False
            num_heads = t.shape[1] // head_dim
            row_stride = t.stride(0)
        elif t.ndim == 3:
            if (
                t.shape[0] != batch_size
                or t.shape[1] <= 0
                or t.shape[2] != head_dim
                or t.stride(2) != 1
                or (t.shape[1] > 1 and t.stride(1) != head_dim)
            ):
                return False
            num_heads = t.shape[1]
            row_stride = t.stride(0)
        else:
            return False
        if row_stride < 0:
            return False
        if (
            require_non_overlapping_rows
            and batch_size > 1
            and row_stride < num_heads * head_dim
        ):
            return False
        return cls._is_tensor_aligned(t, min_align) and (
            (row_stride * t.element_size()) % min_align == 0
        )

    def _resolve_bf16_fused_kv_arg(
        self,
        q: torch.Tensor,
        k_3d: torch.Tensor,
        v: Optional[torch.Tensor],
        forward_batch: ForwardBatch,
        batch_size: int,
    ):
        """Return a validated FusedSetKVBufferArg for 3-in-1 QKNorm+RoPE+KV store, or None."""
        from sglang.kernels.ops.attention.rope import FusedSetKVBufferArg
        from sglang.srt.layers.attention.fused_set_kv_buffer import (
            create_fused_set_kv_buffer_arg,
        )

        kv_heads = k_3d.shape[1]
        kv_dim = kv_heads * self.head_dim
        min_in_align = self.head_dim // 16
        if (
            self.rope_output_dtype is not None
            or getattr(forward_batch, "out_cache_loc", None) is None
            or v is None
            or v.dtype != q.dtype
            or v.device != q.device
            or self.tp_k_head_num != kv_heads
            or self.tp_v_head_num != kv_heads
            or self.qk_head_dim != self.head_dim
            or self.v_head_dim != self.head_dim
            or v.shape
            not in ((batch_size, kv_dim), (batch_size, kv_heads, self.head_dim))
            or not self._can_view_heads_3d(
                v,
                batch_size,
                self.head_dim,
                min_in_align,
                require_non_overlapping_rows=False,
            )
        ):
            return None

        # Inspect raw per-layer KV buffers before flattening so 4D HND
        # (including page_size=1), 5D, non-NHD, or dtype-mismatched pools
        # cleanly fall back to 2-in-1 QKNorm+RoPE with save_kv_cache=True.
        backend = get_attn_backend()
        pool = getattr(backend, "token_to_kv_pool", None)
        if pool is None:
            resolve = getattr(backend, "resolve", None)
            if resolve is not None:
                pool = getattr(
                    resolve(forward_batch.forward_mode), "token_to_kv_pool", None
                )
        if pool is not None:
            if getattr(pool, "use_hnd", False) or getattr(
                pool, "kv_cache_layout", None
            ) not in (None, "nhd"):
                return None
            layer_router = getattr(pool, "layer_router", None)
            if layer_router is not None:
                kv = layer_router.read(self.layer_id)
                raw_k, raw_v = kv.key(), kv.value()
                if raw_k.shape != raw_v.shape or raw_k.stride() != raw_v.stride():
                    return None
                for buf in (raw_k, raw_v):
                    if buf.dtype != q.dtype or buf.device != q.device:
                        return None
                    if buf.ndim == 3:
                        if (
                            buf.shape[1:] != (kv_heads, self.head_dim)
                            or buf.stride(2) != 1
                            or (kv_heads > 1 and buf.stride(1) != self.head_dim)
                        ):
                            return None
                    elif buf.ndim == 2:
                        if buf.shape[1] != kv_dim or buf.stride(1) != 1:
                            return None
                    else:
                        return None

        fused_arg = create_fused_set_kv_buffer_arg(v, self, forward_batch)
        if (
            not isinstance(fused_arg, FusedSetKVBufferArg)
            or fused_arg.k_buffer.ndim != 2
            or fused_arg.v_buffer.ndim != 2
            or fused_arg.k_buffer.shape != fused_arg.v_buffer.shape
            or fused_arg.k_buffer.stride() != fused_arg.v_buffer.stride()
            or fused_arg.k_buffer.shape[1] != kv_dim
            or fused_arg.k_buffer.stride(0) < kv_dim
            or fused_arg.k_buffer.stride(-1) != 1
            or fused_arg.k_buffer.dtype != q.dtype
            or fused_arg.v_buffer.dtype != q.dtype
            or fused_arg.k_buffer.device != q.device
            or fused_arg.v_buffer.device != q.device
            or not self._is_tensor_aligned(fused_arg.k_buffer, min_in_align)
            or not self._is_tensor_aligned(fused_arg.v_buffer, min_in_align)
            or (
                (fused_arg.k_buffer.stride(0) * fused_arg.k_buffer.element_size())
                % min_in_align
                != 0
            )
            or fused_arg.cache_loc is None
            or fused_arg.cache_loc.shape != (batch_size,)
            or not fused_arg.cache_loc.is_contiguous()
            or fused_arg.cache_loc.dtype not in (torch.int32, torch.int64)
            or fused_arg.cache_loc.device != q.device
        ):
            return None
        return fused_arg

    def forward(
        self,
        q,
        k,
        v,
        forward_batch: ForwardBatch,
        save_kv_cache: bool = True,
        key_value_num_tokens: Optional[int] = None,
        positions: Optional[torch.Tensor] = None,
        **kwargs,
    ):
        if positions is not None:
            # Deferred: the fused-store module imports quantization, which imports this one.
            from sglang.srt.layers.attention.fused_set_kv_buffer import (
                create_fused_set_kv_buffer_arg,
                enable_fused_set_kv_buffer,
            )

            can_fuse_kv = (
                self.allow_fused_kv_store
                and save_kv_cache
                and self.k_scale is None
                and self.v_scale is None
                and self.rotary_emb.can_fuse_kv_store(self.head_dim)
                and enable_fused_set_kv_buffer(forward_batch)
                and get_fused_op_backend() is None
            )
            if self.q_norm is not None and self.k_norm is not None:
                from sglang.kernels.ops.attention.qknorm_rope_store import (
                    apply_qknorm_rope_inplace,
                    apply_qknorm_rope_inplace_with_kvcache,
                    apply_qknorm_rope_with_fp8_kvcache,
                    fused_qknorm_rope_runtime_allowed,
                )

                min_in_align = self.head_dim // 16
                cos_align = 8 if getattr(self.rotary_emb, "is_neox_style", False) else 4
                batch_size = positions.size(0) if positions.ndim == 1 else -1
                if (
                    self.head_dim in (64, 128, 256)
                    and q.is_cuda
                    and q.dtype in (torch.bfloat16, torch.float16)
                    and k.dtype == q.dtype
                    and k.device == q.device
                    and self.q_norm.weight.dtype == q.dtype
                    and self.k_norm.weight.dtype == q.dtype
                    and self.q_norm.weight.device == q.device
                    and self.k_norm.weight.device == q.device
                    and self.rotary_emb.cos_sin_cache.device == q.device
                    and positions.ndim == 1
                    and positions.is_contiguous()
                    and positions.dtype in (torch.int32, torch.int64)
                    and positions.device == q.device
                    and self._is_tensor_aligned(self.q_norm.weight, min_in_align)
                    and self._is_tensor_aligned(self.k_norm.weight, min_in_align)
                    and self._is_tensor_aligned(
                        self.rotary_emb.cos_sin_cache, cos_align
                    )
                    and self._can_view_heads_3d(
                        q, batch_size, self.head_dim, min_in_align
                    )
                    and self._can_view_heads_3d(
                        k, batch_size, self.head_dim, min_in_align
                    )
                    and fused_qknorm_rope_runtime_allowed(
                        self.q_norm, self.k_norm, self.rotary_emb
                    )
                ):
                    q_3d = q.view(batch_size, -1, self.head_dim)
                    k_3d = k.view(batch_size, -1, self.head_dim)
                    fused_arg = (
                        self._resolve_bf16_fused_kv_arg(
                            q, k_3d, v, forward_batch, batch_size
                        )
                        if can_fuse_kv
                        else None
                    )
                    if fused_arg is not None:
                        apply_qknorm_rope_inplace_with_kvcache(
                            q_3d,
                            k_3d,
                            fused_arg.value,
                            self.q_norm.weight,
                            self.k_norm.weight,
                            fused_arg.k_buffer,
                            fused_arg.v_buffer,
                            self.rotary_emb.cos_sin_cache,
                            positions,
                            fused_arg.cache_loc,
                            eps=self.q_norm.variance_epsilon,
                            is_neox=self.rotary_emb.is_neox_style,
                            head_dim=self.head_dim,
                            write_k_in_place=not forward_batch.forward_mode.is_decode(),
                        )
                        save_kv_cache = False
                    else:
                        fp8_target = None
                        kv_heads = k_3d.shape[1]
                        kv_dim = kv_heads * self.head_dim
                        min_fp8_align = self.head_dim // 32
                        if (
                            self.allow_fused_kv_store
                            and save_kv_cache
                            and self.rope_output_dtype is None
                            and v is not None
                            and v.dtype == q.dtype
                            and v.device == q.device
                            and v.shape
                            in (
                                (batch_size, kv_dim),
                                (batch_size, kv_heads, self.head_dim),
                            )
                            and self._can_view_heads_3d(
                                v,
                                batch_size,
                                self.head_dim,
                                min_in_align,
                                require_non_overlapping_rows=False,
                            )
                            and getattr(forward_batch, "dcp_kv_mask", None) is None
                            and getattr(forward_batch, "out_cache_loc", None)
                            is not None
                            and self.rotary_emb.can_fuse_kv_store(self.head_dim)
                            and not (
                                forward_batch.forward_mode.is_extend()
                                and (
                                    (
                                        self.use_prefill_attention_wrapper
                                        and is_in_prefill_graph_scope()
                                        and (
                                            is_in_breakable_cuda_graph()
                                            or is_in_full_prefill_graph()
                                        )
                                    )
                                    or padded_extend_real_tokens(
                                        batch_size, forward_batch
                                    )
                                    is not None
                                )
                            )
                        ):
                            backend = get_attn_backend()
                            resolve = getattr(backend, "resolve", None)
                            if resolve is not None:
                                backend = resolve(forward_batch.forward_mode)
                            get_target = getattr(backend, "fused_kv_write_target", None)
                            if get_target is not None:
                                fp8_target = get_target(
                                    self, forward_batch, allow_extend=True
                                )
                        if (
                            fp8_target is not None
                            and fp8_target.k_cache.ndim == 2
                            and fp8_target.v_cache.ndim == 2
                            and fp8_target.k_cache.shape == fp8_target.v_cache.shape
                            and fp8_target.k_cache.stride()
                            == fp8_target.v_cache.stride()
                            and fp8_target.k_cache.shape[1] == kv_dim
                            and fp8_target.k_cache.stride(0) >= kv_dim
                            and fp8_target.k_cache.stride(1) == 1
                            and self._is_tensor_aligned(
                                fp8_target.k_cache, min_fp8_align
                            )
                            and self._is_tensor_aligned(
                                fp8_target.v_cache, min_fp8_align
                            )
                            and fp8_target.k_cache.stride(0) % min_fp8_align == 0
                            and fp8_target.cache_loc.shape == (batch_size,)
                            and fp8_target.cache_loc.is_contiguous()
                            and fp8_target.cache_loc.dtype in (torch.int32, torch.int64)
                            and fp8_target.k_cache.device == q.device
                            and fp8_target.v_cache.device == q.device
                            and fp8_target.cache_loc.device == q.device
                            and fp8_target.k_scale.device == q.device
                            and fp8_target.v_scale.device == q.device
                        ):
                            q = apply_qknorm_rope_with_fp8_kvcache(
                                q_3d,
                                k_3d,
                                v,
                                self.q_norm.weight,
                                self.k_norm.weight,
                                fp8_target.k_cache,
                                fp8_target.v_cache,
                                self.rotary_emb.cos_sin_cache,
                                positions,
                                fp8_target.cache_loc,
                                fp8_target.k_scale,
                                fp8_target.v_scale,
                                eps=self.q_norm.variance_epsilon,
                                is_neox=self.rotary_emb.is_neox_style,
                                head_dim=self.head_dim,
                                quantize_q=fp8_target.quantize_q,
                            )
                            save_kv_cache = False
                        else:
                            apply_qknorm_rope_inplace(
                                q_3d,
                                k_3d,
                                self.q_norm.weight,
                                self.k_norm.weight,
                                self.rotary_emb.cos_sin_cache,
                                positions,
                                eps=self.q_norm.variance_epsilon,
                                is_neox=self.rotary_emb.is_neox_style,
                                head_dim=self.head_dim,
                            )
                else:
                    from sglang.srt.layers.qk_norm import apply_qk_norm

                    allow_inplace_qknorm = (
                        batch_size >= 0
                        and self._can_view_heads_3d(
                            q, batch_size, self.head_dim, min_in_align
                        )
                        and self._can_view_heads_3d(
                            k, batch_size, self.head_dim, min_in_align
                        )
                        and fused_qknorm_rope_runtime_allowed(self.q_norm, self.k_norm)
                    )
                    q, k = apply_qk_norm(
                        q=q,
                        k=k,
                        q_norm=self.q_norm,
                        k_norm=self.k_norm,
                        head_dim=self.head_dim,
                        allow_inplace=allow_inplace_qknorm,
                    )
                    if can_fuse_kv:
                        q, k = self.rotary_emb(
                            positions,
                            q,
                            k,
                            fused_set_kv_buffer_arg=create_fused_set_kv_buffer_arg(
                                v, self, forward_batch
                            ),
                        )
                        save_kv_cache = False
                    else:
                        q, k = self.rotary_emb(positions, q, k)
            elif can_fuse_kv:
                q, k = self.rotary_emb(
                    positions,
                    q,
                    k,
                    fused_set_kv_buffer_arg=create_fused_set_kv_buffer_arg(
                        v, self, forward_batch
                    ),
                )
                save_kv_cache = False
            else:
                q, k = self.rotary_emb(positions, q, k)
            if self.rope_output_dtype is not None:
                q = q.to(self.rope_output_dtype)
                k = k.to(self.rope_output_dtype)
        if k is not None:
            assert v is not None
            k = k.view(
                -1,
                self.tp_k_head_num,
                self.v_head_dim if "k_rope" in kwargs else self.qk_head_dim,
            )
            if "k_rope" not in kwargs:
                v = v.view(-1, self.tp_v_head_num, self.v_head_dim)
        breakable_cg = is_in_breakable_cuda_graph()
        full_cg = is_in_full_prefill_graph()
        use_eager_attention = (
            self.use_prefill_attention_wrapper
            and is_in_prefill_graph_scope()
            and forward_batch.forward_mode.is_extend()
            and (breakable_cg or full_cg)
        )
        if use_eager_attention:
            # `head_cls` identifies DASH: its 2D router inputs return one
            # tensor, unlike MiniMax-M3's 3D dual-output path.
            is_sparse = (
                kwargs.get("idx_q") is not None and kwargs.get("head_cls") is None
            )
            output, idx_output = allocate_attention_outputs(
                self, q, v, kwargs.get("idx_q") if is_sparse else None
            )
            return_lse = not is_sparse and bool(
                kwargs.get("return_lse") or forward_batch.mha_return_lse
            )
            lse = (
                q.new_empty((q.shape[0], self.tp_q_head_num), dtype=torch.float32)
                if return_lse
                else None
            )
            self._eager_attention(
                q,
                k,
                v,
                output,
                save_kv_cache,
                key_value_num_tokens,
                idx_output,
                lse,
                **kwargs,
            )
            if is_sparse:
                return idx_output, output
            if return_lse:
                return output.view(-1, self.tp_q_head_num, self.v_head_dim), lse
            return output
        real_num_tokens = padded_extend_real_tokens(q.shape[0], forward_batch)
        if real_num_tokens is not None:
            return _attention_on_real_rows(
                self,
                real_num_tokens,
                q,
                k,
                v,
                forward_batch,
                save_kv_cache,
                key_value_num_tokens=key_value_num_tokens,
                **kwargs,
            )
        return get_attn_backend().forward(
            q, k, v, self, forward_batch, save_kv_cache, **kwargs
        )

    @eager_on_graph(on_capture=_note_attention_break)
    def _eager_attention(
        self,
        q,
        k,
        v,
        output,
        save_kv_cache: bool = True,
        key_value_num_tokens: Optional[int] = None,
        idx_output=None,
        lse_output=None,
        **kwargs,
    ) -> None:
        """Run real tokens, retaining padded outputs for the next graph segment."""
        forward_batch = get_forward_batch()
        restore_prefill_attention_state(self, forward_batch)
        n = forward_batch.global_num_token_non_padded_cpu
        kv_n = n if key_value_num_tokens is None else key_value_num_tokens
        cache_n = n
        n = attention_query_tokens(forward_batch, n)
        return_lse = bool(kwargs.get("return_lse") or forward_batch.mha_return_lse)
        if not return_lse:
            # A buffer from a capture that wanted an LSE keeps what it holds.
            lse_output = None
        if n == 0:
            output.zero_()
            if idx_output is not None:
                idx_output.zero_()
            if lse_output is not None:
                lse_output.zero_()
        else:
            with attention_input_scope(
                forward_batch, output, n, kv_n, kwargs, cache_tokens=cache_n
            ) as kwargs:
                result = get_attn_backend().forward(
                    q[:n],
                    k[:kv_n] if k is not None else None,
                    v[:kv_n] if v is not None else None,
                    self,
                    forward_batch,
                    save_kv_cache,
                    **kwargs,
                )
            if idx_output is not None:
                idx_result, result = result
                if idx_result is not None:
                    idx_output[:n].view(idx_result.shape).copy_(idx_result)
            elif return_lse:
                result, lse, *_ = result
            if result.data_ptr() != output.data_ptr():
                output[:n].view(result.shape).copy_(result)
            raw = get_prefill_raw_num_tokens()
            raw = attention_output_tokens(forward_batch, raw)
            _zero_padded_tokens(output, raw)
            if idx_output is not None:
                _zero_padded_tokens(idx_output, raw)
            if lse_output is not None:
                lse_output[: lse.shape[0]].copy_(lse)
                lse_output[lse.shape[0] :].zero_()
