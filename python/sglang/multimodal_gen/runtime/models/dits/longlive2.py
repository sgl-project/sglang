# SPDX-License-Identifier: Apache-2.0
from typing import Any

import torch
import torch.nn as nn
from torch.nn.attention.flex_attention import BlockMask

from sglang.kernels.ops.diffusion import (
    LONGLIVE2_FUSED_OPS,
    longlive2_ca_res_ln_modulate,
    longlive2_ln_modulate,
    longlive2_qkv_rmsnorm_rope,
    longlive2_res_gate_ln_modulate,
    longlive2_res_gate_ln_modulate_final,
    longlive2_sa_res_gate_affine_ln,
)
from sglang.multimodal_gen.configs.models.dits.longlive2 import LongLive2VideoConfig
from sglang.multimodal_gen.configs.models.fsdp import is_block
from sglang.multimodal_gen.runtime.distributed import get_sp_world_size
from sglang.multimodal_gen.runtime.layers.kvcache.causal_attention_cache import (
    CausalSelfAttentionKVCache,
    CrossAttentionKVCache,
)
from sglang.multimodal_gen.runtime.layers.layernorm import (
    LayerNormScaleShift,
)
from sglang.multimodal_gen.runtime.layers.quantization.configs.base_config import (
    QuantizationConfig,
)
from sglang.multimodal_gen.runtime.layers.rotary_embedding import get_rotary_pos_embed
from sglang.multimodal_gen.runtime.managers.forward_context import (
    get_forward_context_or_none,
)
from sglang.multimodal_gen.runtime.models.dits.causal_wanvideo import (
    CausalWanTransformer3DModel,
    CausalWanTransformerBlock,
)
from sglang.multimodal_gen.runtime.models.dits.wanvideo import _WanGELUMLP
from sglang.multimodal_gen.runtime.platforms import current_platform


class LongLive2CausalWanTransformerBlock(CausalWanTransformerBlock):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.norm1 = LayerNormScaleShift(
            self.hidden_dim,
            eps=self.norm1.eps,
            elementwise_affine=False,
            dtype=torch.float32,
        )
        self.ffn = _WanGELUMLP(
            self.hidden_dim,
            self.ffn.fc_in.output_size,
            prefix=kwargs.get("prefix", ""),
            quant_config=kwargs.get("quant_config"),
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        temb: torch.Tensor,
        freqs_cis: tuple[torch.Tensor, torch.Tensor],
        block_mask: BlockMask,
        kv_cache: CausalSelfAttentionKVCache | None = None,
        crossattn_cache: CrossAttentionKVCache | None = None,
        current_start: int = 0,
        cache_start: int | None = None,
        *,
        complex_freqs: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if hidden_states.dim() == 4:
            hidden_states = hidden_states.squeeze(1)
        num_frames = temb.shape[1]
        bs, _, _ = hidden_states.shape
        orig_dtype = hidden_states.dtype
        e = self.scale_shift_table + temb.float()
        assert e.shape == (bs, num_frames, 6, self.hidden_dim)
        shift_msa, scale_msa, gate_msa, c_shift_msa, c_scale_msa, c_gate_msa = e.chunk(
            6, dim=2
        )
        assert shift_msa.dtype == torch.float32

        norm_hidden_states = self.norm1(hidden_states, shift_msa, scale_msa)
        query, _ = self.to_q(norm_hidden_states)
        key, _ = self.to_k(norm_hidden_states)
        value, _ = self.to_v(norm_hidden_states)

        if self.norm_q is not None:
            query = self.norm_q(query)
        if self.norm_k is not None:
            key = self.norm_k(key)

        query = query.squeeze(1).unflatten(2, (self.num_attention_heads, -1))
        key = key.squeeze(1).unflatten(2, (self.num_attention_heads, -1))
        value = value.squeeze(1).unflatten(2, (self.num_attention_heads, -1))

        attn_output = self.attn1(
            query,
            key,
            value,
            freqs_cis,
            block_mask,
            kv_cache,
            current_start,
            cache_start,
            complex_freqs=complex_freqs,
        )
        attn_output = attn_output.flatten(2)
        attn_output, _ = self.to_out(attn_output)
        attn_output = attn_output.squeeze(1)

        null_shift = null_scale = torch.zeros(
            (1,), device=hidden_states.device, dtype=hidden_states.dtype
        )
        norm_hidden_states, hidden_states = self.self_attn_residual_norm(
            hidden_states, attn_output, gate_msa, null_shift, null_scale
        )
        norm_hidden_states, hidden_states = (
            norm_hidden_states.to(orig_dtype),
            hidden_states.to(orig_dtype),
        )

        attn_output = self._cross_attn_with_cache(
            norm_hidden_states,
            encoder_hidden_states,
            crossattn_cache,
        )
        norm_hidden_states, hidden_states = self.cross_attn_residual_norm(
            hidden_states, attn_output, 1, c_shift_msa, c_scale_msa
        )
        norm_hidden_states, hidden_states = (
            norm_hidden_states.to(orig_dtype),
            hidden_states.to(orig_dtype),
        )

        ff_output = self.ffn(norm_hidden_states)
        hidden_states = self.mlp_residual(ff_output, c_gate_msa, hidden_states)
        hidden_states = hidden_states.to(orig_dtype)

        return hidden_states


class LongLive2Transformer3DModel(CausalWanTransformer3DModel):
    _fsdp_shard_conditions = [is_block]
    _compile_conditions = [is_block]
    param_names_mapping = LongLive2VideoConfig().param_names_mapping
    reverse_param_names_mapping = LongLive2VideoConfig().reverse_param_names_mapping
    lora_param_names_mapping = LongLive2VideoConfig().lora_param_names_mapping

    def __init__(
        self,
        config: LongLive2VideoConfig,
        hf_config: dict[str, Any],
        quant_config: QuantizationConfig | None = None,
    ) -> None:
        super().__init__(config=config, hf_config=hf_config, quant_config=quant_config)
        inner_dim = config.num_attention_heads * config.attention_head_dim
        self.blocks = nn.ModuleList(
            [
                LongLive2CausalWanTransformerBlock(
                    inner_dim,
                    config.ffn_dim,
                    config.num_attention_heads,
                    config.local_attn_size,
                    config.sink_size,
                    config.qk_norm,
                    config.cross_attn_norm,
                    config.eps,
                    config.added_kv_proj_dim,
                    self._supported_attention_backends,
                    prefix=f"{config.prefix}.blocks.{i}",
                    quant_config=quant_config,
                )
                for i in range(config.num_layers)
            ]
        )
        LONGLIVE2_FUSED_OPS.mark(self)

    def _can_use_fused_path(
        self,
        hidden_states: torch.Tensor,
        kv_cache: list[CausalSelfAttentionKVCache] | None,
        crossattn_cache: list[CrossAttentionKVCache] | None,
    ) -> bool:
        if (
            not LONGLIVE2_FUSED_OPS.is_enabled(self)
            or kv_cache is None
            or crossattn_cache is None
            or not hidden_states.is_cuda
            or hidden_states.dtype not in (torch.bfloat16, torch.float16)
            or torch.compiler.is_compiling()
            or not self.blocks
        ):
            return False
        b0 = self.blocks[0]
        return (
            b0.norm_q is not None
            and b0.norm_k is not None
            and b0.norm_q.weight.numel() == self.hidden_size
            and b0.norm_k.weight.numel() == self.hidden_size
            and not bool(b0.norm_q.cast_x_before_out_mul)
            and not bool(b0.norm_k.cast_x_before_out_mul)
            and not b0.tp_rmsnorm
            and b0.self_attn_residual_norm.norm.weight is not None
            and b0.self_attn_residual_norm.norm.bias is not None
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor | list[torch.Tensor],
        timestep: torch.LongTensor,
        encoder_hidden_states_image: torch.Tensor | list[torch.Tensor] | None = None,
        kv_cache: list[CausalSelfAttentionKVCache] | None = None,
        crossattn_cache: list[CrossAttentionKVCache] | None = None,
        current_start: int = 0,
        cache_start: int = 0,
        start_frame: int | float = 0,
    ) -> torch.Tensor:
        if not self._can_use_fused_path(hidden_states, kv_cache, crossattn_cache):
            return super().forward(
                hidden_states,
                encoder_hidden_states,
                timestep,
                encoder_hidden_states_image=encoder_hidden_states_image,
                kv_cache=kv_cache,
                crossattn_cache=crossattn_cache,
                current_start=current_start,
                cache_start=cache_start,
                start_frame=start_frame,
            )

        orig_dtype = hidden_states.dtype
        if not isinstance(encoder_hidden_states, torch.Tensor):
            encoder_hidden_states = encoder_hidden_states[0]
        if (
            isinstance(encoder_hidden_states_image, list)
            and len(encoder_hidden_states_image) > 0
        ):
            encoder_hidden_states_image = encoder_hidden_states_image[0]
        else:
            encoder_hidden_states_image = None

        batch_size, _, num_frames, height, width = hidden_states.shape
        p_t, p_h, p_w = self.patch_size
        post_patch_num_frames = num_frames // p_t
        post_patch_height = height // p_h
        post_patch_width = width // p_w

        forward_context = get_forward_context_or_none()
        forward_batch = (
            None if forward_context is None else forward_context.forward_batch
        )
        rope_cache = (
            None
            if forward_batch is None
            else forward_batch.extra.setdefault("_causal_wan_rope", {})
        )
        rope_key = (
            post_patch_num_frames,
            post_patch_height,
            post_patch_width,
            start_frame,
            hidden_states.device,
        )
        freqs_cis = None if rope_cache is None else rope_cache.get(rope_key)
        if freqs_cis is None:
            d = self.hidden_size // self.num_attention_heads
            rope_dim_list = [d - 4 * (d // 6), 2 * (d // 6), 2 * (d // 6)]
            freqs_cos, freqs_sin = get_rotary_pos_embed(
                (
                    post_patch_num_frames * get_sp_world_size(),
                    post_patch_height,
                    post_patch_width,
                ),
                self.hidden_size,
                self.num_attention_heads,
                rope_dim_list,
                dtype=(
                    torch.float64
                    if current_platform.is_float64_supported()
                    else torch.float32
                ),
                rope_theta=10000,
                start_frame=start_frame,
            )
            freqs_cis = (
                freqs_cos.to(hidden_states.device).float().contiguous(),
                freqs_sin.to(hidden_states.device).float().contiguous(),
            )
            if rope_cache is not None:
                rope_cache.clear()
                rope_cache[rope_key] = freqs_cis
        cos, sin = freqs_cis

        x = self.patch_embedding(hidden_states)
        x = x.flatten(2).transpose(1, 2).contiguous()
        seq_len = x.shape[1]

        (
            temb_raw,
            timestep_proj,
            encoder_hidden_states,
            encoder_hidden_states_image,
        ) = self.condition_embedder(
            timestep.flatten(), encoder_hidden_states, encoder_hidden_states_image
        )
        timestep_proj = (
            timestep_proj.unflatten(1, (6, self.hidden_size))
            .unflatten(dim=0, sizes=timestep.shape)
            .float()
            .contiguous()
        )
        temb_frames = timestep_proj.shape[1]

        if encoder_hidden_states_image is not None:
            encoder_hidden_states = torch.concat(
                [encoder_hidden_states_image, encoder_hidden_states], dim=1
            )
        assert encoder_hidden_states.dtype == orig_dtype

        final_temb = temb_raw.unflatten(dim=0, sizes=timestep.shape).contiguous()

        normed = longlive2_ln_modulate(
            x,
            self.blocks[0].scale_shift_table,
            timestep_proj,
            num_frames=temb_frames,
            eps=self.blocks[0].norm1.eps,
        )

        num_blocks = len(self.blocks)
        for idx, block in enumerate(self.blocks):
            layer_kv = kv_cache[idx]
            layer_ca = crossattn_cache[idx]
            q_lin, _ = block.to_q(normed)
            k_lin, _ = block.to_k(normed)
            v_lin, _ = block.to_v(normed)

            if layer_kv.can_direct_current_attention(seq_len):
                q_rot, k_rot, v_out = longlive2_qkv_rmsnorm_rope(
                    q_lin,
                    k_lin,
                    v_lin,
                    block.norm_q.weight,
                    block.norm_k.weight,
                    cos,
                    sin,
                    num_heads=block.num_attention_heads,
                    head_dim=block.dim_head,
                    eps=block.norm_q.variance_epsilon,
                )
                attn_output = block.attn1.attn(q_rot, k_rot, v_out)
            elif (
                layer_kv.num_cache_heads == block.num_attention_heads
                and layer_kv.k.is_contiguous()
                and layer_kv.v.is_contiguous()
                and layer_kv.k.dtype == orig_dtype
                and layer_kv.v.dtype == orig_dtype
                and layer_kv.k.shape[0] == batch_size
            ):
                slot = layer_kv.prepare_write_slot(
                    num_new_tokens=seq_len,
                    num_input_heads=block.num_attention_heads,
                    current_chunk_start=current_start,
                    cache_head_start=block.attn1.head_start,
                    debug_name="CausalWan KV cache",
                )
                q_rot, _, _ = longlive2_qkv_rmsnorm_rope(
                    q_lin,
                    k_lin,
                    v_lin,
                    block.norm_q.weight,
                    block.norm_k.weight,
                    cos,
                    sin,
                    num_heads=block.num_attention_heads,
                    head_dim=block.dim_head,
                    eps=block.norm_q.variance_epsilon,
                    k_dst=layer_kv.k,
                    v_dst=layer_kv.v,
                    dst_offset=slot[0],
                )
                cache_view = layer_kv.finalize_write_slot(slot)
                attn_output = block.attn1.attn(q_rot, cache_view.k, cache_view.v)
            else:
                q_rot, k_rot, v_out = longlive2_qkv_rmsnorm_rope(
                    q_lin,
                    k_lin,
                    v_lin,
                    block.norm_q.weight,
                    block.norm_k.weight,
                    cos,
                    sin,
                    num_heads=block.num_attention_heads,
                    head_dim=block.dim_head,
                    eps=block.norm_q.variance_epsilon,
                )
                cache_view = layer_kv.update_and_get_attention_kv(
                    key=k_rot,
                    value=v_out,
                    current_chunk_start=current_start,
                    cache_head_start=block.attn1.head_start,
                    debug_name="CausalWan KV cache",
                )
                attn_output = block.attn1.attn(q_rot, cache_view.k, cache_view.v)

            sa_out = block.to_out(attn_output.flatten(2))[0]
            sa_norm = block.self_attn_residual_norm.norm
            ca_in, x = longlive2_sa_res_gate_affine_ln(
                x,
                sa_out,
                block.scale_shift_table,
                timestep_proj,
                sa_norm.weight,
                sa_norm.bias,
                num_frames=temb_frames,
                eps=sa_norm.eps,
                inplace_x=True,
            )
            ca_out = block._cross_attn_with_cache(
                ca_in,
                encoder_hidden_states,
                layer_ca,
            )
            ffn_in, x = longlive2_ca_res_ln_modulate(
                x,
                ca_out,
                block.scale_shift_table,
                timestep_proj,
                num_frames=temb_frames,
                eps=block.cross_attn_residual_norm.eps,
                inplace_x=True,
            )
            ffn_out = block.ffn(ffn_in)
            if idx + 1 < num_blocks:
                x, normed = longlive2_res_gate_ln_modulate(
                    x,
                    ffn_out,
                    block.scale_shift_table,
                    timestep_proj,
                    self.blocks[idx + 1].scale_shift_table,
                    num_frames=temb_frames,
                    eps=self.blocks[idx + 1].norm1.eps,
                    inplace_x=True,
                )
            else:
                final_normed = longlive2_res_gate_ln_modulate_final(
                    x,
                    ffn_out,
                    block.scale_shift_table,
                    timestep_proj,
                    self.scale_shift_table,
                    final_temb,
                    num_frames=temb_frames,
                    eps=self.norm_out.eps,
                )

        out = self.proj_out(final_normed)
        out = out.reshape(
            batch_size,
            post_patch_num_frames,
            post_patch_height,
            post_patch_width,
            p_t,
            p_h,
            p_w,
            -1,
        )
        out = out.permute(0, 7, 1, 4, 2, 5, 3, 6)
        return out.flatten(6, 7).flatten(4, 5).flatten(2, 3)


EntryClass = LongLive2Transformer3DModel
