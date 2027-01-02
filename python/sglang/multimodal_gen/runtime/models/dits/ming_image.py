# SPDX-License-Identifier: Apache-2.0
# Adapted from inclusionAI/Ming-Image.
import math
from typing import Optional

import torch
from torch import nn
from torch.nn import functional as F

from sglang.kernels.ops.diffusion import (
    BitExactFusionGate,
    can_use_ming_adaln_prep,
    can_use_ming_qkv_qknorm_rope,
    can_use_ming_rmsnorm_scale,
    can_use_ming_transition,
    can_use_rmsnorm_cast_before_weight,
    can_use_rmsnorm_cast_before_weight_scale,
    fused_packed_silu_mul_bitexact,
    ming_adaln_prep,
    ming_qkv_qknorm_rope,
    ming_rmsnorm_res,
    ming_rmsnorm_res_norm_scale,
    ming_rmsnorm_scale,
    rmsnorm_cast_before_weight_bitexact,
    rmsnorm_cast_before_weight_scale_bitexact,
)
from sglang.multimodal_gen.runtime.distributed import get_sp_world_size
from sglang.multimodal_gen.runtime.distributed.parallel_state import (
    get_ulysses_parallel_world_size,
)
from sglang.multimodal_gen.runtime.distributed.parallelism.sequence import (
    gather_seq,
    shard_like,
    shard_seq,
    tail_attn_meta,
)
from sglang.multimodal_gen.runtime.models.dits.zimage import (
    ZImageTransformer2DModel,
    ZImageTransformerBlock,
)
from sglang.multimodal_gen.runtime.utils.logging_utils import init_logger
from sglang.srt.layers.layernorm import RMSNorm
from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph import (
    is_in_breakable_cuda_graph,
)

logger = init_logger(__name__)
_MING_SWIGLU_FUSION = BitExactFusionGate(
    "Ming-Image packed SiLU-mul", per_signature=True
)

_MING_RMSNORM_FUSION = BitExactFusionGate("Ming-Image RMSNorm", per_signature=True)
_MING_NORM_SCALE_FUSION = BitExactFusionGate(
    "Ming-Image RMSNorm epilogue", per_signature=True
)


def _eager_silu_and_mul(x: torch.Tensor) -> torch.Tensor:
    gate, up = x.chunk(2, dim=-1)
    return F.silu(gate) * up


class MingRMSNorm(RMSNorm):
    def __init__(self, dim, eps=1e-5):
        # unlike Z-Image, Ming's reference accumulates the variance in fp32
        super().__init__(dim, eps=eps, cast_x_before_out_mul=True, force_native=True)

    def forward_native(
        self, x, residual=None, post_residual_addition=None, quant_linear=None
    ):
        native = super().forward_native
        if (
            torch.compiler.is_compiling()
            or residual is not None
            or x.shape[-1] != self.hidden_size
            or self.weight.dtype != x.dtype
            or not self.weight.is_contiguous()
            or not can_use_rmsnorm_cast_before_weight(
                device=x.device,
                dtype=x.dtype,
                contiguous=x.is_contiguous(),
                eps=self.variance_epsilon,
            )
        ):
            return native(x, residual, post_residual_addition, quant_linear)
        return _MING_RMSNORM_FUSION.run(
            lambda: rmsnorm_cast_before_weight_bitexact(
                x, self.weight, self.variance_epsilon
            ),
            lambda: native(x),
            sig=(
                x.device.index,
                x.dtype,
                x.shape[-1],
                x.numel() // x.shape[-1] >= 16,
                x.numel() >= 2**29,
                self.variance_epsilon,
            ),
            logger=logger,
            reraise=(ValueError,),
        )


def _ming_norm_scale(x, scale, norm, enable_fused, residual=None):
    def reference():
        y = norm(x) * scale
        return y if residual is None else residual + y

    if (
        not enable_fused
        or torch.compiler.is_compiling()
        or norm.variance_epsilon not in (1e-6, 1e-5)
        or not can_use_rmsnorm_cast_before_weight_scale(x, norm.weight, scale, residual)
    ):
        return reference()
    return _MING_NORM_SCALE_FUSION.run(
        lambda: rmsnorm_cast_before_weight_scale_bitexact(
            x, norm.weight, scale, residual, norm.variance_epsilon
        ),
        reference,
        sig=(x.device, x.dtype, norm.variance_epsilon, residual is not None),
        logger=logger,
        reraise=(ValueError,),
    )


class MingImageTransformerBlock(ZImageTransformerBlock):
    def __init__(self, *args, quant_config=None, **kwargs):
        super().__init__(*args, quant_config=quant_config, **kwargs)
        self.enable_ming_norm_fusion = quant_config is None

    def _norm_scale(self, x, scale, norm):
        return _ming_norm_scale(x, scale, norm, self.enable_ming_norm_fusion)

    def _norm_tanh_mul_add(self, x, gate, residual, norm):
        return _ming_norm_scale(
            x, torch.tanh(gate), norm, self.enable_ming_norm_fusion, residual
        )

    def _forward_attention(
        self,
        hidden_states: torch.Tensor,
        *,
        freqs_cis,
        rope_cos_sin_cache: Optional[torch.Tensor] = None,
        rope_positions: Optional[torch.Tensor] = None,
        attn_mask: Optional[torch.Tensor] = None,
        attn_mask_meta: Optional[dict] = None,
        num_replicated_prefix: int = 0,
        num_replicated_suffix: int = 0,
        skip_sequence_parallel_override: bool = False,
        rope_freqs_complex: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        attn = self.attention
        if (
            attn.use_fused_qkv
            and attn.qk_norm
            and isinstance(attn.norm_q, MingRMSNorm)
            and isinstance(attn.norm_k, MingRMSNorm)
            and attn.norm_q.variance_epsilon == attn.norm_k.variance_epsilon
            and attn.rotary_emb.use_flashinfer
            and not attn.rotary_emb.use_precomputed_cache
            and rope_cos_sin_cache is not None
            and hidden_states.is_cuda
            and hidden_states.dtype == torch.bfloat16
            and hidden_states.ndim == 3
            and attn.local_num_heads == attn.local_num_kv_heads
            and attn.head_dim == 128
            and not torch.compiler.is_compiling()
        ):
            qkv, _ = attn.to_qkv(hidden_states)
            if can_use_ming_qkv_qknorm_rope(
                qkv,
                attn.norm_q.weight,
                attn.norm_k.weight,
                rope_cos_sin_cache,
                rope_positions,
                attn.local_num_heads,
                attn.local_num_kv_heads,
                attn.head_dim,
            ):
                q, k, v = ming_qkv_qknorm_rope(
                    qkv,
                    attn.norm_q.weight,
                    attn.norm_k.weight,
                    rope_cos_sin_cache,
                    rope_positions,
                    attn.local_num_heads,
                    attn.norm_q.variance_epsilon,
                )
                del qkv
                pad_heads = 0
                if attn.attn.sp_attention_mode == "ulysses" and not (
                    skip_sequence_parallel_override or attn.attn.skip_sequence_parallel
                ):
                    pad_heads = -q.shape[2] % get_ulysses_parallel_world_size()
                if pad_heads:
                    reuse_padding = (
                        not torch.is_grad_enabled()
                        and not torch.compiler.is_compiling()
                        and not is_in_breakable_cuda_graph()
                        and not torch.cuda.is_current_stream_capturing()
                    )
                    q, k, v = (
                        attn._pad_heads(
                            tensor, slot=slot, pad_heads=pad_heads, reuse=reuse_padding
                        )
                        for slot, tensor in enumerate((q, k, v))
                    )
                out = attn.attn(
                    q,
                    k,
                    v,
                    attn_mask=attn_mask,
                    attn_mask_meta=attn_mask_meta,
                    num_replicated_prefix=num_replicated_prefix,
                    num_replicated_suffix=num_replicated_suffix,
                    skip_sequence_parallel_override=skip_sequence_parallel_override,
                )
                del q, k, v
                if pad_heads:
                    out = out[:, :, :-pad_heads, :]
                out = out.flatten(2)
                out, _ = attn.to_out[0](out)
                return out

        return attn(
            hidden_states,
            freqs_cis=freqs_cis,
            rope_cos_sin_cache=rope_cos_sin_cache,
            rope_positions=rope_positions,
            attn_mask=attn_mask,
            attn_mask_meta=attn_mask_meta,
            num_replicated_prefix=num_replicated_prefix,
            num_replicated_suffix=num_replicated_suffix,
            skip_sequence_parallel_override=skip_sequence_parallel_override,
            rope_freqs_complex=rope_freqs_complex,
        )

    def _can_use_hopper_block_fusion(
        self,
        x: torch.Tensor,
        scale_msa_gate: torch.Tensor,
        pending_ffn=None,
    ) -> bool:
        if not (
            self.enable_ming_norm_fusion
            and isinstance(self.attention_norm1, MingRMSNorm)
            and isinstance(self.attention_norm2, MingRMSNorm)
            and isinstance(self.ffn_norm1, MingRMSNorm)
            and isinstance(self.ffn_norm2, MingRMSNorm)
            and self.attention_norm1.variance_epsilon
            == self.attention_norm2.variance_epsilon
            == self.ffn_norm1.variance_epsilon
            == self.ffn_norm2.variance_epsilon
            and can_use_ming_adaln_prep(scale_msa_gate)
            and can_use_ming_rmsnorm_scale(
                x,
                self.attention_norm1.weight,
                scale_msa_gate[:, : self.dim].unsqueeze(1),
            )
            and self.attention_norm2.weight.is_contiguous()
            and self.ffn_norm1.weight.is_contiguous()
            and self.ffn_norm2.weight.is_contiguous()
        ):
            return False
        if pending_ffn is not None:
            prev_ffn_out, prev_gate_mlp, prev_ffn_norm2 = pending_ffn
            if not (
                isinstance(prev_ffn_norm2, MingRMSNorm)
                and prev_ffn_norm2.variance_epsilon
                == self.attention_norm1.variance_epsilon
                and can_use_ming_transition(
                    prev_ffn_out,
                    x,
                    prev_ffn_norm2.weight,
                    prev_gate_mlp,
                    self.attention_norm1.weight,
                    scale_msa_gate[:, : self.dim].unsqueeze(1),
                )
            ):
                return False
        return True

    def forward(
        self,
        x: torch.Tensor,
        freqs_cis,
        adaln_input: Optional[torch.Tensor] = None,
        rope_cos_sin_cache: Optional[torch.Tensor] = None,
        rope_positions: Optional[torch.Tensor] = None,
        attn_mask: Optional[torch.Tensor] = None,
        attn_mask_meta: Optional[dict] = None,
        num_replicated_prefix: int = 0,
        num_replicated_suffix: int = 0,
        skip_sequence_parallel_override: bool = False,
        *,
        rope_freqs_complex: Optional[torch.Tensor] = None,
        pending_ffn=None,
        defer_ffn_residual: bool = False,
    ):
        if self.modulation:
            assert adaln_input is not None
            scale_msa_gate, _ = self.adaLN_modulation(adaln_input)
            if self._can_use_hopper_block_fusion(x, scale_msa_gate, pending_ffn):
                eps = self.attention_norm1.variance_epsilon
                scale_msa, gate_msa, scale_mlp, gate_mlp = ming_adaln_prep(
                    scale_msa_gate
                )
                if pending_ffn is not None:
                    prev_ffn_out, prev_gate_mlp, prev_ffn_norm2 = pending_ffn
                    x, attn_in = ming_rmsnorm_res_norm_scale(
                        prev_ffn_out,
                        x,
                        prev_ffn_norm2.weight,
                        prev_gate_mlp,
                        self.attention_norm1.weight,
                        scale_msa,
                        eps,
                    )
                else:
                    attn_in = ming_rmsnorm_scale(
                        x, self.attention_norm1.weight, scale_msa, eps
                    )
                attn_out = self._forward_attention(
                    attn_in,
                    freqs_cis=freqs_cis,
                    rope_cos_sin_cache=rope_cos_sin_cache,
                    rope_positions=rope_positions,
                    attn_mask=attn_mask,
                    attn_mask_meta=attn_mask_meta,
                    num_replicated_prefix=num_replicated_prefix,
                    num_replicated_suffix=num_replicated_suffix,
                    skip_sequence_parallel_override=skip_sequence_parallel_override,
                    rope_freqs_complex=rope_freqs_complex,
                )
                x, ffn_in = ming_rmsnorm_res_norm_scale(
                    attn_out,
                    x,
                    self.attention_norm2.weight,
                    gate_msa,
                    self.ffn_norm1.weight,
                    scale_mlp,
                    eps,
                )
                del attn_out
                ffn_out = self.feed_forward(ffn_in)
                del ffn_in
                if defer_ffn_residual:
                    return x, (ffn_out, gate_mlp, self.ffn_norm2)
                return ming_rmsnorm_res(
                    ffn_out, x, self.ffn_norm2.weight, gate_mlp, eps
                )

            if pending_ffn is not None:
                prev_ffn_out, prev_gate_mlp, prev_ffn_norm2 = pending_ffn
                x = x + prev_ffn_norm2(prev_ffn_out) * prev_gate_mlp
            out = super().forward(
                x,
                freqs_cis,
                adaln_input=adaln_input,
                rope_cos_sin_cache=rope_cos_sin_cache,
                rope_positions=rope_positions,
                attn_mask=attn_mask,
                attn_mask_meta=attn_mask_meta,
                num_replicated_prefix=num_replicated_prefix,
                num_replicated_suffix=num_replicated_suffix,
                skip_sequence_parallel_override=skip_sequence_parallel_override,
                rope_freqs_complex=rope_freqs_complex,
            )
            return (out, None) if defer_ffn_residual else out

        # Unmodulated context_refiner block
        attn_input = self.attention_norm1(x)
        attn_out = self._forward_attention(
            attn_input,
            freqs_cis=freqs_cis,
            rope_cos_sin_cache=rope_cos_sin_cache,
            rope_positions=rope_positions,
            attn_mask=attn_mask,
            attn_mask_meta=attn_mask_meta,
            num_replicated_prefix=num_replicated_prefix,
            num_replicated_suffix=num_replicated_suffix,
            skip_sequence_parallel_override=skip_sequence_parallel_override,
            rope_freqs_complex=rope_freqs_complex,
        )
        x = x + self.attention_norm2(attn_out)
        x = x + self.ffn_norm2(self.feed_forward(self.ffn_norm1(x)))
        return x


class MingSiluAndMul(nn.Module):
    def forward(self, x):
        # Inductor can fuse the reference expression while tracing.
        if torch.compiler.is_compiling():
            return _eager_silu_and_mul(x)

        can_fuse = (
            x.is_cuda
            and x.dtype is torch.bfloat16
            and x.dim() == 3
            and x.stride(-1) == 1
            and x.stride(-2) >= x.shape[-1]
            and x.stride(0) == x.shape[1] * x.stride(1)
            and x.shape[-1] % 2 == 0
            and x.numel() > 0
        )
        if not can_fuse:
            return _eager_silu_and_mul(x)

        # The first tensor of each layout is compared bit-for-bit against eager.
        return _MING_SWIGLU_FUSION.run(
            lambda: fused_packed_silu_mul_bitexact(x),
            lambda: _eager_silu_and_mul(x),
            sig=(
                x.dtype,
                x.device,
                x.shape[0],
                x.shape[-1],
                x.stride(-2),
                x.stride(-1),
            ),
            logger=logger,
        )


class MingImageTransformer2DModel(ZImageTransformer2DModel):
    """Ming-Image's joint DiT, sharing Z-Image blocks and TP/SP attention."""

    norm_cls = MingRMSNorm
    block_cls = MingImageTransformerBlock
    _no_split_modules = ["MingImageTransformerBlock"]
    _aliases = ["DiffusionTransformer"]

    def __init__(self, config, hf_config, quant_config=None):
        super().__init__(config, hf_config, quant_config)
        self.learned_padding = config.alignment_padding_mode == "learned"
        if not self.learned_padding:
            del self.x_pad_token, self.cap_pad_token
            self.register_buffer(
                "x_pad_token", torch.zeros(1, self.dim, device="cpu"), persistent=False
            )
            self.register_buffer(
                "cap_pad_token",
                torch.zeros(1, self.dim, device="cpu"),
                persistent=False,
            )
        self.layer_names = ["noise_refiner", "context_refiner", "layers"]
        for layer in (*self.noise_refiner, *self.context_refiner, *self.layers):
            layer.feed_forward.act = MingSiluAndMul()

    def forward(
        self,
        hidden_states,
        encoder_hidden_states,
        timestep,
        direct_embeddings,
        reference_latents=None,
        **kwargs,
    ):
        x = hidden_states
        batch_size, channels, output_frames, height, width = x.shape
        if reference_latents is not None:
            x = torch.cat((x, reference_latents), 2)
        frames = x.shape[2]
        x = x.reshape(batch_size, channels, frames, height // 2, 2, width // 2, 2)
        x = x.permute(0, 2, 3, 5, 4, 6, 1).flatten(1, 3).flatten(2)
        x_length = x.shape[1]
        sp_size = get_sp_world_size()
        x_target = math.ceil(x_length / 32) * 32
        x = F.pad(x, (0, 0, 0, x_target - x_length))
        x, _ = self.all_x_embedder["2-1"](x)
        x = self._replace_padding_with_token_mask(
            x,
            (torch.arange(x_target, device=x.device) < x_length).unsqueeze(0),
            self.x_pad_token,
        )
        cap, _ = self.cap_embedder(encoder_hidden_states)
        cap = torch.cat((cap, direct_embeddings), 1)
        cap_length = cap.shape[1]
        cap_target = math.ceil(cap_length / 32) * 32
        cap = F.pad(cap, (0, 0, 0, cap_target - cap_length))
        cap = self._replace_padding_with_token_mask(
            cap,
            (torch.arange(cap_target, device=cap.device) < cap_length).unsqueeze(0),
            self.cap_pad_token,
        )

        cap_ids = self.create_coordinate_grid(
            (cap_target, 1, 1), (1, 0, 0), x.device
        ).flatten(0, 2)
        x_ids = self.create_coordinate_grid(
            (frames, height // 2, width // 2), (cap_target + 1, 0, 0), x.device
        ).flatten(0, 2)
        x_ids = F.pad(x_ids, (0, 0, 0, x_target - x_length))
        x_valid = x_target if self.learned_padding else x_length
        cap_valid = cap_target if self.learned_padding else cap_length
        x_freqs, cap_freqs = self.rotary_emb(x_ids), self.rotary_emb(cap_ids)
        # Freqs are rebuilt every forward, so the identity-keyed _get_rope_cache
        # would never hit.
        x_rope_cos_sin_cache, x_rope_positions, x_rope_freqs_complex = (
            self._build_rope_cache(x_freqs)
        )
        cap_rope_cos_sin_cache, cap_rope_positions, cap_rope_freqs_complex = (
            self._build_rope_cache(cap_freqs)
        )
        x_mask, x_meta = self._get_attn_mask_and_meta(
            "_ming_x_mask", [x_valid] * batch_size, x_target, x.device
        )
        cap_mask, cap_meta = self._get_attn_mask_and_meta(
            "_ming_cap_mask", [cap_valid] * batch_size, cap_target, x.device
        )
        adaln = self.t_embedder(((1000.0 - timestep) / 1000.0) * self.t_scale).to(
            x.dtype
        )
        pending_ffn = None
        last_noise = len(self.noise_refiner) - 1
        for idx, layer in enumerate(self.noise_refiner):
            defer = idx < last_noise
            res = layer(
                x,
                x_freqs,
                adaln,
                rope_cos_sin_cache=x_rope_cos_sin_cache,
                rope_positions=x_rope_positions,
                attn_mask=x_mask,
                attn_mask_meta=x_meta,
                skip_sequence_parallel_override=True,
                rope_freqs_complex=x_rope_freqs_complex,
                pending_ffn=pending_ffn,
                defer_ffn_residual=defer,
            )
            if defer:
                x, pending_ffn = res
            else:
                x, pending_ffn = res, None
        for layer in self.context_refiner:
            cap = layer(
                cap,
                cap_freqs,
                rope_cos_sin_cache=cap_rope_cos_sin_cache,
                rope_positions=cap_rope_positions,
                attn_mask=cap_mask,
                attn_mask_meta=cap_meta,
                rope_freqs_complex=cap_rope_freqs_complex,
            )
        if sp_size > 1:
            # masked alignment rows never contribute; learned registers must stay
            x, cap = x[:, :x_valid], cap[:, :cap_valid]
            x_freqs = tuple(freq[:x_valid] for freq in x_freqs)
            cap_freqs = tuple(freq[:cap_valid] for freq in cap_freqs)
        unified = torch.cat((x, cap), 1)
        freqs = tuple(
            torch.cat((image_freq, text_freq), -2)
            for image_freq, text_freq in zip(x_freqs, cap_freqs)
        )
        mask, meta = self._get_joint_attn_mask_and_meta(
            [x_valid] * batch_size,
            x_target,
            [cap_valid] * batch_size,
            cap_target,
            x.device,
        )
        if sp_size > 1:
            # shard the complete joint sequence, with only global-tail padding
            unified, shard = shard_seq(unified)
            freqs = tuple(shard_like(freq, shard, dim=0) for freq in freqs)
            mask, meta = None, tail_attn_meta(shard, batch_size, x.device)
        rope_cos_sin_cache, rope_positions, rope_freqs_complex = self._build_rope_cache(
            freqs
        )
        pending_ffn = None
        last_layer = len(self.layers) - 1
        for idx, layer in enumerate(self.layers):
            defer = idx < last_layer
            res = layer(
                unified,
                freqs,
                adaln,
                rope_cos_sin_cache=rope_cos_sin_cache,
                rope_positions=rope_positions,
                attn_mask=mask,
                attn_mask_meta=meta,
                rope_freqs_complex=rope_freqs_complex,
                pending_ffn=pending_ffn,
                defer_ffn_residual=defer,
            )
            if defer:
                unified, pending_ffn = res
            else:
                unified, pending_ffn = res, None
        if sp_size == 1:
            unified = unified[:, :x_target]
        output = self.all_final_layer["2-1"](unified, adaln)
        if sp_size > 1:
            output = gather_seq(output, shard.orig_len)
        output = output[:, :x_length].reshape(
            batch_size, frames, height // 2, width // 2, 2, 2, channels
        )
        output = output.permute(0, 6, 1, 2, 4, 3, 5).reshape(
            batch_size, channels, frames, height, width
        )
        return -output[:, :, :output_frames]


EntryClass = MingImageTransformer2DModel
