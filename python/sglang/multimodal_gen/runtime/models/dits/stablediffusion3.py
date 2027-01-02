# SPDX-License-Identifier: Apache-2.0
"""StableDiffusion3 Transformer model implementation."""

from functools import lru_cache
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from diffusers.models.attention import JointTransformerBlock
from diffusers.models.embeddings import CombinedTimestepTextProjEmbeddings, PatchEmbed
from diffusers.models.normalization import AdaLayerNormContinuous

from sglang.kernels.arch import current_arch
from sglang.kernels.ops.diffusion import (
    can_use_linear_gelu,
    can_use_sd3_hopper_kernels,
    fused_linear_gelu_tanh,
    sd3_dual_gated_res_layernorm_mod,
    sd3_gated_res_add,
    sd3_gated_res_layernorm_mod,
    sd3_layernorm_dual_mod,
    sd3_layernorm_mod,
    sd3_qkv_rmsnorm_cat,
)
from sglang.multimodal_gen.configs.models.dits.stablediffusion3 import (
    StableDiffusion3TransformerConfig,
)
from sglang.multimodal_gen.runtime.managers.forward_context import (
    get_forward_context,
    request_allows_lossless,
)
from sglang.multimodal_gen.runtime.managers.memory_managers.layerwise.mixin import (
    LayerwiseOffloadableModuleMixin,
)
from sglang.multimodal_gen.runtime.models.dits.base import CachableDiT
from sglang.multimodal_gen.runtime.utils.logging_utils import init_logger
from sglang.srt.utils import is_device_stream_capturing

logger = init_logger(__name__)


@lru_cache(maxsize=8)
def _get_sm90_fa3_fn(device_index: int):
    """Return Hopper SM90 FlashAttention-3 callable strictly on SM90 CUDA."""
    del device_index
    if not torch.cuda.is_available() or not current_arch().is_sm(9, 0):
        return None
    try:
        import sgl_fa3

        return sgl_fa3.flash_attn_with_kvcache
    except Exception:
        return None


def _is_plain_linear(mod: Any) -> bool:
    return type(mod) is nn.Linear


def _pack_qkv_views(
    q_proj: nn.Linear,
    k_proj: nn.Linear,
    v_proj: nn.Linear,
    cache_holder: nn.Module,
    attr_name: str,
) -> tuple[torch.Tensor, torch.Tensor | None] | None:
    """Pack Q/K/V Linear weights into one contiguous buffer without extra VRAM.

    Rebinds ``to_q/to_k/to_v.weight.data`` (and bias) as views into the single
    contiguous buffer so ``state_dict()`` and parameter shapes stay identical.
    """
    if not (
        _is_plain_linear(q_proj)
        and _is_plain_linear(k_proj)
        and _is_plain_linear(v_proj)
    ):
        return None
    qw, kw, vw = q_proj.weight, k_proj.weight, v_proj.weight
    if (
        not qw.is_cuda
        or qw.shape != kw.shape
        or qw.shape != vw.shape
        or qw.dtype != kw.dtype
        or qw.dtype != vw.dtype
        or qw.device != kw.device
        or qw.device != vw.device
    ):
        return None
    has_bias = (
        q_proj.bias is not None and k_proj.bias is not None and v_proj.bias is not None
    )
    if (q_proj.bias is None) != (k_proj.bias is None) or (q_proj.bias is None) != (
        v_proj.bias is None
    ):
        return None

    cached = getattr(cache_holder, attr_name, None)
    if cached is not None:
        w_packed, b_packed, q_ptr, k_ptr, v_ptr = cached
        if (
            qw.data_ptr() == q_ptr
            and kw.data_ptr() == k_ptr
            and vw.data_ptr() == v_ptr
            and w_packed.device == qw.device
            and w_packed.dtype == qw.dtype
        ):
            return w_packed, b_packed

    if is_device_stream_capturing(qw.device):
        return None

    d_out = qw.shape[0]
    w_packed = torch.cat([qw.data, kw.data, vw.data], dim=0).contiguous()
    qw.data = w_packed[:d_out]
    kw.data = w_packed[d_out : 2 * d_out]
    vw.data = w_packed[2 * d_out :]

    b_packed: torch.Tensor | None = None
    if has_bias:
        b_packed = torch.cat(
            [q_proj.bias.data, k_proj.bias.data, v_proj.bias.data], dim=0
        ).contiguous()
        q_proj.bias.data = b_packed[:d_out]
        k_proj.bias.data = b_packed[d_out : 2 * d_out]
        v_proj.bias.data = b_packed[2 * d_out :]

    setattr(
        cache_holder,
        attr_name,
        (w_packed, b_packed, qw.data_ptr(), kw.data_ptr(), vw.data_ptr()),
    )
    return w_packed, b_packed


def _get_rmsnorm_weight(
    norm: Any, dtype: torch.dtype, device: torch.device
) -> torch.Tensor | None:
    if norm is None:
        return None
    w = getattr(norm, "weight", None)
    if w is None or getattr(norm, "bias", None) is not None:
        return None
    if w.device != device or w.dtype != dtype:
        return None
    return w


def _run_attention_bshd(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    use_fa3: bool,
) -> torch.Tensor:
    bsz, seq_len, num_heads, head_dim = q.shape
    if use_fa3:
        fa3_fn = _get_sm90_fa3_fn(q.device.index)
        if fa3_fn is not None:
            return fa3_fn(q, k, v).reshape(bsz, seq_len, num_heads * head_dim)
    out = F.scaled_dot_product_attention(
        q.transpose(1, 2),
        k.transpose(1, 2),
        v.transpose(1, 2),
        dropout_p=0.0,
        is_causal=False,
    )
    return out.transpose(1, 2).reshape(bsz, seq_len, num_heads * head_dim)


def _run_ffn_gelu_tanh(
    ff: nn.Module, x: torch.Tensor, allow_fused_linear_gelu: bool
) -> torch.Tensor:
    fc1 = ff.net[0].proj
    fc2 = ff.net[2]
    if allow_fused_linear_gelu and can_use_linear_gelu(fc1, x):
        h = fused_linear_gelu_tanh(x, fc1.weight, fc1.bias)
    else:
        h = F.gelu(fc1(x), approximate="tanh")
    return fc2(h)


def _try_fused_joint_block(
    block: JointTransformerBlock,
    hidden_states: torch.Tensor,
    encoder_hidden_states: torch.Tensor,
    temb_silu: torch.Tensor,
    allow_lossless: bool,
) -> tuple[torch.Tensor | None, torch.Tensor] | None:
    """Fast fused CUDA path for diffusers JointTransformerBlock (SD3 / SD3.5)."""
    if (
        block._chunk_size is not None
        or not can_use_sd3_hopper_kernels(hidden_states)
        or not can_use_sd3_hopper_kernels(encoder_hidden_states)
        or hidden_states.dtype != encoder_hidden_states.dtype
        or temb_silu.dtype != hidden_states.dtype
    ):
        return None

    attn = block.attn
    num_heads = attn.heads
    dim = hidden_states.shape[-1]
    head_dim = dim // num_heads
    if head_dim not in (64, 128) or num_heads * head_dim != dim:
        return None

    # Validate linear modules and pack QKV views once with zero extra VRAM.
    img_qkv_packed = _pack_qkv_views(
        attn.to_q, attn.to_k, attn.to_v, attn, "_sgl_packed_qkv"
    )
    txt_qkv_packed = _pack_qkv_views(
        attn.add_q_proj, attn.add_k_proj, attn.add_v_proj, attn, "_sgl_packed_add_qkv"
    )
    if img_qkv_packed is None or txt_qkv_packed is None:
        return None
    if not _is_plain_linear(attn.to_out[0]):
        return None
    if not block.context_pre_only and not _is_plain_linear(attn.to_add_out):
        return None

    attn2_qkv_packed = None
    if block.use_dual_attention:
        attn2 = block.attn2
        if attn2 is None or not _is_plain_linear(attn2.to_out[0]):
            return None
        attn2_qkv_packed = _pack_qkv_views(
            attn2.to_q, attn2.to_k, attn2.to_v, attn2, "_sgl_packed_qkv"
        )
        if attn2_qkv_packed is None:
            return None

    # Validate RMSNorm weights (if present).
    dtype = hidden_states.dtype
    device = hidden_states.device
    has_qk_norm = attn.norm_q is not None
    if has_qk_norm:
        norm_q_w = _get_rmsnorm_weight(attn.norm_q, dtype, device)
        norm_k_w = _get_rmsnorm_weight(attn.norm_k, dtype, device)
        norm_add_q_w = _get_rmsnorm_weight(attn.norm_added_q, dtype, device)
        norm_add_k_w = _get_rmsnorm_weight(attn.norm_added_k, dtype, device)
        if (
            norm_q_w is None
            or norm_k_w is None
            or norm_add_q_w is None
            or norm_add_k_w is None
        ):
            return None
        qk_eps = float(getattr(attn.norm_q, "eps", 1e-6))
    else:
        norm_q_w = norm_k_w = norm_add_q_w = norm_add_k_w = None
        qk_eps = 1e-6

    # Validate FFN linears (GELU tanh).
    if not (
        hasattr(block.ff, "net")
        and len(block.ff.net) >= 3
        and hasattr(block.ff.net[0], "proj")
        and _is_plain_linear(block.ff.net[0].proj)
        and _is_plain_linear(block.ff.net[2])
    ):
        return None
    if not block.context_pre_only and not (
        hasattr(block.ff_context, "net")
        and len(block.ff_context.net) >= 3
        and hasattr(block.ff_context.net[0], "proj")
        and _is_plain_linear(block.ff_context.net[0].proj)
        and _is_plain_linear(block.ff_context.net[2])
    ):
        return None

    # 1. adaLN norm1 (image) + norm1_context (text)
    if block.use_dual_attention:
        emb = block.norm1.linear(temb_silu)
        (
            shift_msa,
            scale_msa,
            gate_msa,
            shift_mlp,
            scale_mlp,
            gate_mlp,
            shift_msa2,
            scale_msa2,
            gate_msa2,
        ) = emb.chunk(9, dim=1)
        norm_h, norm_h2 = sd3_layernorm_dual_mod(
            hidden_states, shift_msa, scale_msa, shift_msa2, scale_msa2, 1e-6
        )
    else:
        emb = block.norm1.linear(temb_silu)
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = emb.chunk(
            6, dim=1
        )
        norm_h = sd3_layernorm_mod(hidden_states, shift_msa, scale_msa, 1e-6)
        norm_h2 = None
        gate_msa2 = None

    if block.context_pre_only:
        c_emb = block.norm1_context.linear(temb_silu)
        c_scale_msa, c_shift_msa = c_emb.chunk(2, dim=1)
        norm_c = sd3_layernorm_mod(
            encoder_hidden_states, c_shift_msa, c_scale_msa, 1e-6
        )
        c_gate_msa = c_shift_mlp = c_scale_mlp = c_gate_mlp = None
    else:
        c_emb = block.norm1_context.linear(temb_silu)
        (
            c_shift_msa,
            c_scale_msa,
            c_gate_msa,
            c_shift_mlp,
            c_scale_mlp,
            c_gate_mlp,
        ) = c_emb.chunk(6, dim=1)
        norm_c = sd3_layernorm_mod(
            encoder_hidden_states, c_shift_msa, c_scale_msa, 1e-6
        )

    # 2. Fused QKV projections (2 GEMMs instead of 6)
    img_qkv = F.linear(norm_h, img_qkv_packed[0], img_qkv_packed[1])
    txt_qkv = F.linear(norm_c, txt_qkv_packed[0], txt_qkv_packed[1])

    # 3. Single fused QKV split + QK-RMSNorm + [img, txt] concat -> BSHD
    q, k, v = sd3_qkv_rmsnorm_cat(
        img_qkv,
        txt_qkv,
        norm_q_w,
        norm_k_w,
        norm_add_q_w,
        norm_add_k_w,
        num_heads,
        head_dim,
        qk_eps,
    )

    # 4. Joint attention (SM90 FA3 when available, SDPA fallback otherwise)
    l_img = hidden_states.shape[1]
    attn_joint = _run_attention_bshd(q, k, v, use_fa3=allow_lossless)
    attn_out = attn.to_out[0](attn_joint[:, :l_img])

    # 5. Optional dual self-attention (SD3.5-medium)
    if block.use_dual_attention:
        attn2 = block.attn2
        img_qkv2 = F.linear(norm_h2, attn2_qkv_packed[0], attn2_qkv_packed[1])
        has_qk2 = attn2.norm_q is not None
        nq2 = _get_rmsnorm_weight(attn2.norm_q, dtype, device) if has_qk2 else None
        nk2 = _get_rmsnorm_weight(attn2.norm_k, dtype, device) if has_qk2 else None
        q2, k2, v2 = sd3_qkv_rmsnorm_cat(
            img_qkv2, None, nq2, nk2, None, None, num_heads, head_dim, qk_eps
        )
        attn_out2 = attn2.to_out[0](
            _run_attention_bshd(q2, k2, v2, use_fa3=allow_lossless)
        )
        hidden_states, norm_h_mlp = sd3_dual_gated_res_layernorm_mod(
            hidden_states,
            attn_out,
            gate_msa,
            attn_out2,
            gate_msa2,
            shift_mlp,
            scale_mlp,
            1e-6,
        )
    else:
        hidden_states, norm_h_mlp = sd3_gated_res_layernorm_mod(
            hidden_states, attn_out, gate_msa, shift_mlp, scale_mlp, 1e-6
        )

    # 6. Image FFN + gated residual add
    ff_out = _run_ffn_gelu_tanh(block.ff, norm_h_mlp, allow_lossless)
    hidden_states = sd3_gated_res_add(hidden_states, ff_out, gate_mlp)

    # 7. Context branch
    if block.context_pre_only:
        return None, hidden_states

    c_attn_out = attn.to_add_out(attn_joint[:, l_img:])
    encoder_hidden_states, norm_c_mlp = sd3_gated_res_layernorm_mod(
        encoder_hidden_states,
        c_attn_out,
        c_gate_msa,
        c_shift_mlp,
        c_scale_mlp,
        1e-6,
    )
    c_ff_out = _run_ffn_gelu_tanh(block.ff_context, norm_c_mlp, allow_lossless)
    encoder_hidden_states = sd3_gated_res_add(
        encoder_hidden_states, c_ff_out, c_gate_mlp
    )
    return encoder_hidden_states, hidden_states


class SD3Transformer2DModel(CachableDiT, LayerwiseOffloadableModuleMixin):
    _no_split_modules = ["JointTransformerBlock"]
    _skip_layerwise_casting_patterns = ["pos_embed", "norm"]
    layer_names = ["transformer_blocks"]

    def __init__(
        self,
        config: StableDiffusion3TransformerConfig,
        hf_config: dict[str, Any] | None = None,
        quant_config=None,
    ):
        super().__init__(config=config, hf_config=hf_config)
        arch_config = self.config
        sample_size = arch_config.sample_size
        patch_size = arch_config.patch_size
        in_channels = arch_config.in_channels
        num_layers = arch_config.num_layers
        attention_head_dim = arch_config.attention_head_dim
        num_attention_heads = arch_config.num_attention_heads
        joint_attention_dim = arch_config.joint_attention_dim
        caption_projection_dim = arch_config.caption_projection_dim
        pooled_projection_dim = arch_config.pooled_projection_dim
        out_channels = arch_config.out_channels
        pos_embed_max_size = arch_config.pos_embed_max_size
        dual_attention_layers = arch_config.dual_attention_layers
        qk_norm = arch_config.qk_norm

        self.out_channels = out_channels if out_channels is not None else in_channels
        self.inner_dim = num_attention_heads * attention_head_dim
        self.patch_size = patch_size

        self.pos_embed = PatchEmbed(
            height=sample_size,
            width=sample_size,
            patch_size=patch_size,
            in_channels=in_channels,
            embed_dim=self.inner_dim,
            pos_embed_max_size=pos_embed_max_size,
        )
        self.time_text_embed = CombinedTimestepTextProjEmbeddings(
            embedding_dim=self.inner_dim, pooled_projection_dim=pooled_projection_dim
        )
        self.context_embedder = nn.Linear(joint_attention_dim, caption_projection_dim)

        self.transformer_blocks = nn.ModuleList(
            [
                JointTransformerBlock(
                    dim=self.inner_dim,
                    num_attention_heads=num_attention_heads,
                    attention_head_dim=attention_head_dim,
                    context_pre_only=i == num_layers - 1,
                    qk_norm=qk_norm,
                    use_dual_attention=i in dual_attention_layers,
                )
                for i in range(num_layers)
            ]
        )

        self.norm_out = AdaLayerNormContinuous(
            self.inner_dim, self.inner_dim, elementwise_affine=False, eps=1e-6
        )
        self.proj_out = nn.Linear(
            self.inner_dim, patch_size * patch_size * self.out_channels, bias=True
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor | None = None,
        pooled_projections: torch.Tensor | None = None,
        timestep: torch.LongTensor | None = None,
        block_controlnet_hidden_states: list | None = None,
        guidance: torch.Tensor | None = None,
        joint_attention_kwargs: dict[str, Any] | None = None,
        skip_layers: list[int] | None = None,
    ) -> torch.Tensor:
        if encoder_hidden_states is None:
            raise ValueError("encoder_hidden_states must be provided.")
        if pooled_projections is None:
            raise ValueError("pooled_projections must be provided.")

        encoder_embeddings = encoder_hidden_states

        height, width = hidden_states.shape[-2:]

        hidden_states = self.pos_embed(hidden_states)
        temb = self.time_text_embed(timestep, pooled_projections)
        encoder_embeddings = self.context_embedder(encoder_embeddings)

        skip_layer_set = set(skip_layers) if skip_layers else set()

        if block_controlnet_hidden_states is not None:
            interval_control = len(self.transformer_blocks) / len(
                block_controlnet_hidden_states
            )
        else:
            interval_control = 0

        forward_batch = get_forward_context().forward_batch
        spectrum_enabled = forward_batch is not None and forward_batch.enable_spectrum
        run_transformer_blocks = (
            self.begin_spectrum_step() if spectrum_enabled else True
        )

        use_fast_blocks = (
            not joint_attention_kwargs
            and can_use_sd3_hopper_kernels(hidden_states)
            and can_use_sd3_hopper_kernels(encoder_embeddings)
            and hidden_states.dtype == encoder_embeddings.dtype
        )
        temb_silu = F.silu(temb).to(hidden_states.dtype) if use_fast_blocks else None
        allow_lossless = request_allows_lossless() if use_fast_blocks else False

        if run_transformer_blocks:
            for index_block, block in enumerate(self.transformer_blocks):
                if index_block not in skip_layer_set:
                    fused_res = (
                        _try_fused_joint_block(
                            block,
                            hidden_states,
                            encoder_embeddings,
                            temb_silu,
                            allow_lossless,
                        )
                        if use_fast_blocks and encoder_embeddings is not None
                        else None
                    )
                    if fused_res is not None:
                        encoder_embeddings, hidden_states = fused_res
                    else:
                        encoder_embeddings, hidden_states = block(
                            hidden_states=hidden_states,
                            encoder_hidden_states=encoder_embeddings,
                            temb=temb,
                            joint_attention_kwargs=joint_attention_kwargs,
                        )

                # controlnet residual
                if (
                    block_controlnet_hidden_states is not None
                    and block.context_pre_only is False
                ):
                    hidden_states = (
                        hidden_states
                        + block_controlnet_hidden_states[
                            int(index_block / interval_control)
                        ]
                    )
            if spectrum_enabled:
                self.spectrum_record_features(hidden_states)
        else:
            if spectrum_enabled:
                hidden_states = self.spectrum_predict_features(hidden_states)

        if use_fast_blocks and can_use_sd3_hopper_kernels(hidden_states):
            out_emb = self.norm_out.linear(temb_silu)
            out_scale, out_shift = out_emb.chunk(2, dim=1)
            hidden_states = sd3_layernorm_mod(
                hidden_states, out_shift, out_scale, float(self.norm_out.norm.eps)
            )
        else:
            hidden_states = self.norm_out(hidden_states, temb)
        hidden_states = self.proj_out(hidden_states)

        # unpatchify
        patch_size = self.patch_size
        height = height // patch_size
        width = width // patch_size

        hidden_states = hidden_states.reshape(
            shape=(
                hidden_states.shape[0],
                height,
                width,
                patch_size,
                patch_size,
                self.out_channels,
            )
        )
        hidden_states = hidden_states.permute(0, 5, 1, 3, 2, 4)
        output = hidden_states.reshape(
            shape=(
                hidden_states.shape[0],
                self.out_channels,
                height * patch_size,
                width * patch_size,
            )
        )

        return output


# Entry class for registry
EntryClass = SD3Transformer2DModel
