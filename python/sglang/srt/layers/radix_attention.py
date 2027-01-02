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
            # Deferred: fused_set_kv_buffer and cp.utils transitively import quantization -> radix_attention.
            from sglang.srt.layers.attention.fused_set_kv_buffer import (
                create_fused_set_kv_buffer_arg,
                enable_fused_set_kv_buffer,
            )
            from sglang.srt.layers.cp.utils import is_cp_active

            if self.q_norm is not None and self.k_norm is not None:
                from sglang.kernels.ops.attention.qknorm_rope_store import (
                    apply_qknorm_rope_inplace,
                    apply_qknorm_rope_inplace_with_kvcache,
                    apply_qknorm_rope_with_fp8_kvcache,
                    fused_qknorm_rope_runtime_allowed,
                )
                from sglang.kernels.ops.attention.rope import FusedSetKVBufferArg

                backend = get_attn_backend()
                resolve = getattr(backend, "resolve", None)
                if resolve is not None:
                    backend = resolve(forward_batch.forward_mode)
                can_fuse_store = (
                    self.allow_fused_kv_store
                    and save_kv_cache
                    and self.rope_output_dtype is None
                    and v is not None
                    and forward_batch.out_cache_loc is not None
                    and not getattr(backend, "fa_skip_kv_cache", False)
                    and getattr(backend, "_kv_shard_pool", None) is None
                    and self.rotary_emb.can_fuse_kv_store(self.head_dim)
                )

                if (
                    q.is_cuda
                    and q.dtype in (torch.bfloat16, torch.float16)
                    and positions.ndim == 1
                    and fused_qknorm_rope_runtime_allowed(
                        self.q_norm, self.k_norm, self.rotary_emb
                    )
                ):
                    batch_size = positions.size(0)
                    q_3d = q.view(batch_size, -1, self.head_dim)
                    k_3d = k.view(batch_size, -1, self.head_dim)
                    kv_dim = k_3d.shape[1] * self.head_dim
                    cp_active: Optional[bool] = None
                    fused_arg = None
                    if (
                        can_fuse_store
                        and q.dtype == torch.bfloat16
                        and self.k_scale is None
                        and self.v_scale is None
                        and self.qk_head_dim == self.head_dim == self.v_head_dim
                        and backend.token_to_kv_pool.dtype == torch.bfloat16
                    ):
                        cp_active = is_cp_active(forward_batch)
                        if not cp_active and enable_fused_set_kv_buffer(
                            forward_batch, cp_active=cp_active, kv_sharded=False
                        ):
                            cand = create_fused_set_kv_buffer_arg(
                                v, self, forward_batch
                            )
                            if (
                                isinstance(cand, FusedSetKVBufferArg)
                                and cand.k_buffer.shape[1] == kv_dim
                            ):
                                fused_arg = cand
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
                        get_target = (
                            getattr(backend, "fused_kv_write_target", None)
                            if can_fuse_store and not cp_active
                            else None
                        )
                        if (
                            get_target is not None
                            and forward_batch.dcp_kv_mask is None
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
                            if cp_active is None:
                                cp_active = is_cp_active(forward_batch)
                            if not cp_active:
                                fp8_target = get_target(
                                    self,
                                    forward_batch,
                                    allow_extend=True,
                                    cp_active=cp_active,
                                )
                        if fp8_target is not None:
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

                    q, k = apply_qk_norm(
                        q=q,
                        k=k,
                        q_norm=self.q_norm,
                        k_norm=self.k_norm,
                        head_dim=self.head_dim,
                        allow_inplace=fused_qknorm_rope_runtime_allowed(
                            self.q_norm, self.k_norm
                        ),
                    )
                    if (
                        q.is_cuda
                        and can_fuse_store
                        and k.dtype == torch.bfloat16
                        and self.k_scale is None
                        and self.v_scale is None
                        and not self.rotary_emb._forward_hooks
                        and positions.dtype == forward_batch.out_cache_loc.dtype
                        and enable_fused_set_kv_buffer(forward_batch, kv_sharded=False)
                        and get_fused_op_backend() is None
                    ):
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
            elif (
                self.allow_fused_kv_store
                and save_kv_cache
                and self.k_scale is None
                and self.v_scale is None
                and self.rotary_emb.can_fuse_kv_store(self.head_dim)
                and enable_fused_set_kv_buffer(forward_batch)
                and get_fused_op_backend() is None
            ):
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
