import re
from functools import lru_cache
from typing import TYPE_CHECKING, Optional

import torch
import torch.nn.functional as F

from sglang.srt.hardware_backend.npu.kv_capability import DSA_KV_QUANT_BLOCK_SIZE
from sglang.srt.hardware_backend.npu.utils import is_npu_arch35, npu_format_cast
from sglang.srt.model_executor.forward_context import (
    get_attn_backend,
    get_token_to_kv_pool,
)
from sglang.srt.runtime_context import get_disagg
from sglang.srt.utils import get_bool_env_var, is_npu

if is_npu():
    from sgl_kernel_npu.operators.attention import mla_prolog_v3
    from sgl_kernel_npu.operators.mem_cache import kv_rmsnorm_rope_cache
    from sgl_kernel_npu.operators.quant import (
        dynamic_mx_quant,
        dynamic_quant,
    )
    from sgl_kernel_npu.operators.rope import interleave_rope

if TYPE_CHECKING:
    from sglang.srt.layers.quantization.base_config import QuantizationConfig


@lru_cache(maxsize=1)
def is_mla_preprocess_enabled() -> bool:
    return get_bool_env_var("SGLANG_NPU_USE_MLAPO")


@lru_cache(maxsize=1)
def is_fia_nz() -> bool:
    """Whether MLA KV cache uses the FIA NZ physical layout.

    This is a cache-layout choice, not an MLAPO-only optimization. MLAPO can
    write NZ cache directly, while the ordinary MLA path writes the same
    layout through ``NPUMLATokenToKVPool``. Keeping the switch independent
    lets models such as Kimi-K3 use FIA NZ without selecting MLAPO.
    """
    return get_bool_env_var("SGLANG_USE_FIA_NZ")


def round_up(val: int, align: int) -> int:
    if align == 0:
        return 0
    return -(val // -align) * align


def transdata(nd_mat, block_size: tuple = (16, 16)):
    r = round_up(nd_mat.shape[0], block_size[0])
    c = round_up(nd_mat.shape[1], block_size[1])
    r_pad = r - nd_mat.shape[0]
    c_pad = c - nd_mat.shape[1]
    nd_mat = F.pad(nd_mat, ((0, r_pad, 0, c_pad)))
    nz_mat = torch.permute(
        torch.reshape(
            nd_mat,
            (r // block_size[0], block_size[0], c // block_size[1], block_size[1]),
        ),
        [2, 0, 1, 3],
    )
    nz_mat = torch.reshape(
        nz_mat, (nz_mat.shape[0], nz_mat.shape[1] * nz_mat.shape[2], nz_mat.shape[3])
    )
    return nz_mat


def trans_rope_weight(weight, rope_dim):
    weight_1 = weight[..., -rope_dim::2, :].contiguous()
    weight_2 = weight[..., -rope_dim + 1 :: 2, :].contiguous()
    weight[..., -rope_dim:, :] = torch.cat([weight_1, weight_2], dim=-2)

    return weight.contiguous()


class NPUFusedMLAPreprocess(torch.nn.Module):
    def __init__(
        self,
        fused_qkv_a_proj_with_mqa,
        q_a_layernorm,
        kv_a_layernorm,
        q_b_proj,
        w_kc,
        rotary_emb,
        layer_id,
        num_local_heads,
        qk_nope_head_dim,
        qk_rope_head_dim,
        v_head_dim,
        quant_config: Optional["QuantizationConfig"] = None,
        kv_quant_scheme=None,
    ):
        super().__init__()
        self.qkv_a_proj = fused_qkv_a_proj_with_mqa
        self.q_a_layernorm = q_a_layernorm
        self.kv_a_layernorm = kv_a_layernorm
        self.q_b_proj = q_b_proj
        self.w_kc = w_kc.contiguous()
        self.rotary_emb = rotary_emb
        self.layer_id = layer_id
        self.quant_config = quant_config
        self.kv_quant_scheme = kv_quant_scheme
        self.has_preprocess_weights = False
        self.dtype = None

        self.q_lora_rank = self.q_b_proj.input_size  # 1536
        self.kv_lora_rank = self.kv_a_layernorm.hidden_size  # 512
        self.num_local_heads = num_local_heads  # tp
        self.qk_nope_head_dim = qk_nope_head_dim  # 128
        self.qk_rope_head_dim = qk_rope_head_dim  # 64
        self.qk_head_dim = qk_nope_head_dim + qk_rope_head_dim
        self.v_head_dim = v_head_dim
        q_b_scale = getattr(self.q_b_proj, "weight_scale", None)
        self.q_b_proj_weight_scale = (
            q_b_scale.view(1, -1).to(torch.float) if q_b_scale is not None else None
        )
        self.is_npu_arch35 = is_npu_arch35()
        self.no_rope_mlaprolog = None
        if rotary_emb is None:
            # MLAProlog V4 supports no-RoPE with BF16 or FP8 KV.
            from sgl_kernel_npu.operators.attention import mlaprolog_v4

            self.no_rope_mlaprolog = mlaprolog_v4

        # Resolve the MLAProlog mode once from the loaded projection methods.
        # INT8 dtype alone cannot distinguish static from dynamic W8A8.
        from sglang.srt.hardware_backend.npu.quantization.linear_method_npu import (
            NPUMXFP8LinearMethod,
            NPUW8A8Int8DynamicLinearMethod,
        )

        kernels = [
            getattr(getattr(layer, "scheme", None), "kernel", layer.quant_method)
            for layer in (self.qkv_a_proj, self.q_b_proj)
        ]
        # Each dynamic scheme also specifies its precision and scale layout.
        dynamic_quant_modes = (
            (NPUW8A8Int8DynamicLinearMethod, 2),
            (NPUMXFP8LinearMethod, 3),
        )
        self.weight_quant_mode = None
        for method, mode in dynamic_quant_modes:
            if all(isinstance(kernel, method) for kernel in kernels):
                self.weight_quant_mode = mode
                break
        if self.weight_quant_mode is None and self.is_npu_arch35:
            # Block-FP8 checkpoints can be converted to the same MXFP8 layout
            # after loading while retaining their Fp8LinearMethod wrappers.
            def has_mxfp8_layout(layer):
                scale = getattr(layer, "weight_scale_inv", None)
                return (
                    layer.weight.dtype == torch.float8_e4m3fn
                    and scale is not None
                    and scale.ndim == 3
                    and scale.shape[-1] == 2
                    and scale.dtype in (torch.uint8, torch.float8_e8m0fnu)
                )

            if all(
                has_mxfp8_layout(layer) for layer in (self.qkv_a_proj, self.q_b_proj)
            ):
                self.weight_quant_mode = 3
        if self.weight_quant_mode is None and self.qkv_a_proj.weight.dtype in (
            torch.float16,
            torch.bfloat16,
        ):
            if self.q_b_proj.weight.dtype in (torch.float16, torch.bfloat16):
                self.weight_quant_mode = 0
            elif (
                self.q_b_proj.weight.dtype == torch.int8
                and self.q_b_proj_weight_scale is not None
            ):
                self.weight_quant_mode = 1

    def preprocess_weights(self, hidden_states):
        self.dummy = torch.zeros(
            (hidden_states.shape[-1]),
            dtype=hidden_states.dtype,
            device=hidden_states.device,
        )
        self.qkv_a_proj_input_offset = self.qkv_a_proj.input_offset.to(dtype=torch.int8)
        self.q_b_proj_input_offset = self.q_b_proj.input_offset.to(dtype=torch.int8)

        # matmul_0 weight [7168, 2112]
        fused_qkv_a_proj_with_mqa_weight_q = self.qkv_a_proj.weight.data[
            :, : self.q_lora_rank
        ].clone()  # [7168, 1536]
        fused_qkv_a_proj_with_mqa_weight_kv = self.qkv_a_proj.weight.data[
            :, self.q_lora_rank :
        ].clone()  # [7168, 576]
        # rope fit
        fused_qkv_a_proj_with_mqa_weight_kv_t = (
            fused_qkv_a_proj_with_mqa_weight_kv.t().contiguous()
        )
        fused_qkv_a_proj_with_mqa_weight_kv_t = trans_rope_weight(
            fused_qkv_a_proj_with_mqa_weight_kv_t, self.qk_rope_head_dim
        )
        fused_qkv_a_proj_with_mqa_weight_kv = (
            fused_qkv_a_proj_with_mqa_weight_kv_t.t().contiguous()
        )
        # cat nz
        fused_qkv_a_proj_with_mqa_weight_new = torch.cat(
            (fused_qkv_a_proj_with_mqa_weight_kv, fused_qkv_a_proj_with_mqa_weight_q),
            dim=-1,
        )
        fused_qkv_a_proj_with_mqa_weight = (
            fused_qkv_a_proj_with_mqa_weight_new.t().contiguous()
        )
        fused_qkv_a_proj_with_mqa_weight_nz = (
            transdata(fused_qkv_a_proj_with_mqa_weight, block_size=(16, 32))
            .unsqueeze(0)
            .contiguous()
        )
        self.qkv_a_proj_weight_nz = npu_format_cast(fused_qkv_a_proj_with_mqa_weight_nz)

        # matmul_0 deq_scale [2112]
        fused_qkv_a_proj_with_mqa_deq_scale_q = self.qkv_a_proj.deq_scale.data[
            : self.q_lora_rank
        ].clone()  # [7168, 1536]
        fused_qkv_a_proj_with_mqa_deq_scale_kv = self.qkv_a_proj.deq_scale.data[
            self.q_lora_rank :
        ].clone()  # [7168, 576]
        # rope fit
        fused_qkv_a_proj_with_mqa_deq_scale_kv = (
            fused_qkv_a_proj_with_mqa_deq_scale_kv.reshape(
                self.kv_lora_rank + self.qk_rope_head_dim, -1
            ).contiguous()
        )
        fused_qkv_a_proj_with_mqa_deq_scale_kv = trans_rope_weight(
            fused_qkv_a_proj_with_mqa_deq_scale_kv, self.qk_rope_head_dim
        )
        fused_qkv_a_proj_with_mqa_deq_scale_kv = (
            fused_qkv_a_proj_with_mqa_deq_scale_kv.view(
                self.kv_lora_rank + self.qk_rope_head_dim
            ).contiguous()
        )
        self.qkv_a_proj_deq_scale_kvq = torch.cat(
            (
                fused_qkv_a_proj_with_mqa_deq_scale_kv,
                fused_qkv_a_proj_with_mqa_deq_scale_q,
            ),
            dim=-1,
        )

        # matmul_0 quant_bias [2112]
        fused_qkv_a_proj_with_mqa_quant_bias_q = self.qkv_a_proj.quant_bias.data[
            : self.q_lora_rank
        ].clone()  # [7168, 1536]
        fused_qkv_a_proj_with_mqa_quant_bias_kv = self.qkv_a_proj.quant_bias.data[
            self.q_lora_rank :
        ].clone()  # [7168, 576]
        # rope fit
        fused_qkv_a_proj_with_mqa_quant_bias_kv = (
            fused_qkv_a_proj_with_mqa_quant_bias_kv.reshape(
                self.kv_lora_rank + self.qk_rope_head_dim, -1
            ).contiguous()
        )
        fused_qkv_a_proj_with_mqa_quant_bias_kv = trans_rope_weight(
            fused_qkv_a_proj_with_mqa_quant_bias_kv, self.qk_rope_head_dim
        )
        fused_qkv_a_proj_with_mqa_quant_bias_kv = (
            fused_qkv_a_proj_with_mqa_quant_bias_kv.view(
                self.kv_lora_rank + self.qk_rope_head_dim
            ).contiguous()
        )
        self.qkv_a_proj_quant_bias_kvq = torch.cat(
            (
                fused_qkv_a_proj_with_mqa_quant_bias_kv,
                fused_qkv_a_proj_with_mqa_quant_bias_q,
            ),
            dim=-1,
        )

        # matmul_1 weight [1536, num_head * 192]
        q_b_proj_weight = self.q_b_proj.weight.data.clone()
        q_b_proj_weight = q_b_proj_weight.t().reshape(
            self.num_local_heads, self.qk_nope_head_dim + self.qk_rope_head_dim, -1
        )
        q_b_proj_weight = trans_rope_weight(q_b_proj_weight, self.qk_rope_head_dim)
        q_b_proj_weight = q_b_proj_weight.reshape(
            self.num_local_heads * (self.qk_nope_head_dim + self.qk_rope_head_dim), -1
        )
        q_b_proj_weight_nz = (
            transdata(q_b_proj_weight, block_size=(16, 32)).unsqueeze(0).contiguous()
        )
        self.q_b_proj_weight_nz = npu_format_cast(q_b_proj_weight_nz)

        # matmul_1 deq_scale [num_head * 192]
        q_b_proj_deq_scale = self.q_b_proj.deq_scale.data.clone()
        q_b_proj_deq_scale = q_b_proj_deq_scale.reshape(
            self.num_local_heads, self.qk_nope_head_dim + self.qk_rope_head_dim, -1
        )
        q_b_proj_deq_scale = trans_rope_weight(
            q_b_proj_deq_scale, self.qk_rope_head_dim
        )
        self.q_b_proj_deq_scale = q_b_proj_deq_scale.reshape(
            self.num_local_heads * (self.qk_nope_head_dim + self.qk_rope_head_dim)
        )

        # matmul_1 quant_bias [num_head * 192]
        q_b_proj_quant_bias = self.q_b_proj.quant_bias.data.clone()
        q_b_proj_quant_bias = q_b_proj_quant_bias.reshape(
            self.num_local_heads, self.qk_nope_head_dim + self.qk_rope_head_dim, -1
        )
        q_b_proj_quant_bias = trans_rope_weight(
            q_b_proj_quant_bias, self.qk_rope_head_dim
        )
        self.q_b_proj_quant_bias = q_b_proj_quant_bias.reshape(
            self.num_local_heads * (self.qk_nope_head_dim + self.qk_rope_head_dim)
        )

    def mlaprolog_preprocess_weight(self):
        # MLAPrologV3 weight quantization modes (self.weight_quant_mode) used here:
        #   0: No weight quantization. QKV-A and Q-B weights are FP16/BF16.
        #   1: Partial INT8 quantization. Only weight_uq_qr (Q-B projection)
        #      is INT8; weight_dq and weight_dkv_kr (QKV-A projection) remain
        #      FP16/BF16. dequant_scale_w_uq_qr is required.
        #   2: Dynamic INT8 activations and per-channel INT8 QKV-A/Q-B weights.
        #   3: MXFP8 quantization. token_x, weight_dq, weight_uq_qr, and
        #      weight_dkv_kr use MXFP8 with their corresponding dequant scales.
        #      weight_uk remains unquantized.
        projections = (self.qkv_a_proj, self.q_b_proj)
        expected_shapes = (
            (
                self.qkv_a_proj.input_size,
                self.q_lora_rank + self.kv_lora_rank + self.qk_rope_head_dim,
            ),
            (self.q_lora_rank, self.num_local_heads * self.qk_head_dim),
        )
        if self.weight_quant_mode == 2:
            if self.rotary_emb is not None and self.rotary_emb.is_neox_style:
                raise RuntimeError("Dynamic INT8 MLAProlog requires interleaved RoPE")
            # ModelSlim has already transposed INT8 weights to [K, N].
            for norm in (self.q_a_layernorm, self.kv_a_layernorm):
                bias = getattr(norm, "bias", None)
                if bias is not None and torch.count_nonzero(bias).item():
                    raise RuntimeError(
                        "Dynamic INT8 MLAProlog does not support an RMSNorm bias"
                    )
            for layer, shape in zip(projections, expected_shapes):
                if (
                    layer.weight.dtype != torch.int8
                    or tuple(layer.weight.shape) != shape
                ):
                    raise RuntimeError(
                        "Unsupported ModelSlim dynamic INT8 MLA weight layout"
                    )
                if layer.weight_scale.numel() != shape[1]:
                    raise RuntimeError(
                        "Dynamic INT8 MLAProlog requires per-channel scales"
                    )
            qkv_weight = self.qkv_a_proj.weight.data
            qb_weight = self.q_b_proj.weight.data
            qkv_scale = self.qkv_a_proj.weight_scale.float().reshape(-1)
            self.qkv_a_proj_scale_q = (
                qkv_scale[: self.q_lora_rank].view(1, -1).contiguous()
            )
            self.qkv_a_proj_scale_kv = (
                qkv_scale[self.q_lora_rank :].view(1, -1).contiguous()
            )
            self.q_b_proj_scale = (
                self.q_b_proj.weight_scale.float().view(1, -1).contiguous()
            )
            # A packed INT8 KV cache takes an FP32 [1] clip factor. Alpha=1
            # matches the pool writer's unclipped dynamic quantization; it is
            # created once so warmup and graph capture reuse the tensor.
            self.k_nope_clip_alpha = torch.ones(
                1, dtype=torch.float32, device=qkv_weight.device
            )
        elif self.weight_quant_mode == 3:
            checkpoint_scales = []
            for layer, (k_dim, n_dim) in zip(projections, expected_shapes):
                scale = getattr(layer, "weight_scale_inv", None)
                if (
                    layer.weight.dtype != torch.float8_e4m3fn
                    or tuple(layer.weight.shape) != (k_dim, n_dim)
                    or k_dim % 64
                    or scale is None
                    or tuple(scale.shape) != (k_dim // 64, n_dim, 2)
                    or scale.dtype not in (torch.uint8, torch.float8_e8m0fnu)
                ):
                    raise RuntimeError(
                        "MLAProlog requires the NPUMXFP8 ND weight/paired-scale layout"
                    )
                # Invert the mainline post-load views. No source copy or live mutation.
                checkpoint_scales.append(
                    scale.data.transpose(0, 1).reshape(n_dim, k_dim // 32)
                )
            qkv_weight = self.qkv_a_proj.weight.data
            qkv_scale, qb_scale = checkpoint_scales
            self.qkv_a_proj_scale_q = (
                qkv_scale[: self.q_lora_rank].contiguous().view(torch.float8_e8m0fnu)
            )
            self.qkv_a_proj_scale_kv = (
                qkv_scale[self.q_lora_rank :].contiguous().view(torch.float8_e8m0fnu)
            )
            self.q_b_proj_scale = qb_scale.contiguous().view(torch.float8_e8m0fnu)
            qb_weight = self.q_b_proj.weight.data.contiguous()
        elif self.weight_quant_mode in (0, 1):
            qkv_weight = self.qkv_a_proj.weight.data.transpose(0, 1)
            if self.weight_quant_mode == 0:
                qb_weight = self.q_b_proj.weight.data.transpose(0, 1).contiguous()
            else:
                qb_weight = self.q_b_proj.weight
        else:
            raise RuntimeError(
                "Unsupported MLAProlog QKV-A/Q-B quantization combination"
            )

        q_weight = qkv_weight[:, : self.q_lora_rank].contiguous()
        kv_weight = qkv_weight[:, self.q_lora_rank :].contiguous()

        self.q_a_proj_weight = npu_format_cast(q_weight)
        self.kv_a_proj_weight = npu_format_cast(kv_weight)
        self.q_b_proj_weight = (
            qb_weight if self.weight_quant_mode == 1 else npu_format_cast(qb_weight)
        )

        # Dynamic INT8 keeps the original projections for extend and indexers.
        if self.weight_quant_mode != 2 and get_disagg().disaggregation_mode != "null":
            qkv_weight.data.untyped_storage().resize_(0)

    def get_sin_cos(self, positions):
        cos_sin = self.rotary_emb.cos_sin_cache[positions]
        cos, sin = cos_sin.chunk(2, dim=-1)
        cos = cos.repeat(1, 2)
        sin = sin.repeat(1, 2)
        return cos, sin

    def get_kv_cache_and_cache_idx(self, forward_batch):
        k_cache, v_cache = get_token_to_kv_pool().get_kv_buffer(self.layer_id)
        slot_mapping = forward_batch.out_cache_loc.to(dtype=torch.int32)
        return k_cache, v_cache, slot_mapping

    def forward_absorb_prepare_npu_rms_norm_cache(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        forward_batch,
        zero_allocator,
    ):
        bsz, _ = hidden_states.view(-1, hidden_states.shape[-1]).shape
        self.dtype = hidden_states.dtype
        if self.layer_id == 0:
            self.cos, self.sin = self.get_sin_cos(positions)
            self.rotary_emb.cos_cached, self.rotary_emb.sin_cache = self.cos, self.sin
        else:
            self.cos, self.sin = self.rotary_emb.cos_cached, self.rotary_emb.sin_cache

        self.kvCache, self.kvCacheRope, self.slotmapping = (
            self.get_kv_cache_and_cache_idx(forward_batch)
        )

        if not self.has_preprocess_weights:
            self.has_preprocess_weights = True

        cos, sin = self.cos, self.sin

        if self.q_lora_rank is not None:
            fused_qkv_a_proj_out = self.qkv_a_proj(hidden_states)[0]
            q_lowrank, latent_cache = fused_qkv_a_proj_out.split(
                [self.q_lora_rank, self.kv_lora_rank + self.qk_rope_head_dim], dim=-1
            )
            q = self.q_a_layernorm(q_lowrank)
            q = self.q_b_proj(q)[0].view(-1, self.num_local_heads, self.qk_head_dim)
        else:
            q = self.q_proj(hidden_states)[0].view(
                -1, self.num_local_heads, self.qk_head_dim
            )
            latent_cache = self.kv_a_proj_with_mqa(hidden_states)[0]

        q_nope, q_pe = torch.split(
            q, [self.qk_nope_head_dim, self.qk_rope_head_dim], dim=-1
        )  # b*s,n,d

        q_nope = q_nope.view(-1, self.num_local_heads, self.qk_nope_head_dim)
        q_nope = torch.matmul(q_nope.transpose(0, 1), self.w_kc).transpose(0, 1)

        q_pe = q_pe.view(-1, self.num_local_heads, 1, self.qk_rope_head_dim)
        cos = cos.view(-1, 1, 1, self.qk_rope_head_dim)
        sin = sin.view(-1, 1, 1, self.qk_rope_head_dim)
        q_pe = interleave_rope(q_pe, cos, sin)  # (B,N,S,D)
        q_pe = q_pe.view(cos.shape[0], self.num_local_heads, self.qk_rope_head_dim)

        latent_cache = latent_cache.view(
            -1, 1, 1, self.kv_lora_rank + self.qk_rope_head_dim
        )  # (B*S,N,1,D)

        cache_mode = "PA_NZ" if is_fia_nz() else "PA_BNSD"
        self.kvCache = self.kvCache.view(
            -1,
            get_attn_backend().page_size,
            1,
            get_attn_backend().kv_lora_rank,
        )
        self.kvCacheRope = self.kvCacheRope.view(
            -1,
            get_attn_backend().page_size,
            1,
            get_attn_backend().qk_rope_head_dim,
        )
        k_rope, k_nope, _, _ = kv_rmsnorm_rope_cache(
            latent_cache,
            self.kv_a_layernorm.weight,
            cos,
            sin,
            self.slotmapping.to(torch.int64),
            self.kvCacheRope,
            self.kvCache,
            epsilon=self.kv_a_layernorm.variance_epsilon,
            cache_mode=cache_mode,
        )

        return (q_pe, k_rope, q_nope, k_nope, forward_batch, zero_allocator, positions)

    def forward_mlapo(self, positions, hidden_states, forward_batch, zero_allocator):
        # Imported lazily so this module stays importable on CPU-only hosts.
        from sgl_kernel_npu.operators.attention import mla_preprocess

        input_dtype = hidden_states.dtype
        if not self.has_preprocess_weights:
            self.preprocess_weights(hidden_states)
            self.has_preprocess_weights = True
            self.dtype = hidden_states.dtype

        if self.layer_id == 0:
            cos, sin = self.get_sin_cos(positions)
            self.rotary_emb.cos_cached, self.rotary_emb.sin_cache = cos, sin
        else:
            cos, sin = self.rotary_emb.cos_cached, self.rotary_emb.sin_cache

        k_cache, v_cache, slot_mapping = self.get_kv_cache_and_cache_idx(forward_batch)

        q_nope_out = torch.empty(
            (hidden_states.shape[0], self.w_kc.shape[0], k_cache.shape[-1]),
            dtype=input_dtype,
            device=hidden_states.device,
        )
        q_rope_out = torch.empty(
            (hidden_states.shape[0], self.w_kc.shape[0], v_cache.shape[-1]),
            dtype=input_dtype,
            device=hidden_states.device,
        )
        if is_fia_nz():
            kv_shape, kv_rope_shape = k_cache.shape, v_cache.shape
            num_blocks, block_size, num_heads, _ = kv_shape
            k_cache = k_cache.view(
                num_blocks, num_heads * self.kv_lora_rank // 16, block_size, 16
            )
            v_cache = v_cache.view(
                num_blocks, num_heads * self.qk_rope_head_dim // 16, block_size, 16
            )
        # TODO: dummy inputs to be removed
        # https://github.com/sgl-project/sgl-kernel-npu/issues/78
        if hasattr(self.q_a_layernorm, "bias"):
            q_a_layernorm_bias = self.q_a_layernorm.bias
        else:
            q_a_layernorm_bias = self.dummy

        mla_preprocess(
            hidden_states,
            self.dummy,
            self.dummy,
            self.qkv_a_proj_weight_nz,
            self.qkv_a_proj_deq_scale_kvq,
            self.q_a_layernorm.weight,
            q_a_layernorm_bias,
            self.q_b_proj_weight_nz,
            self.q_b_proj_deq_scale,
            self.kv_a_layernorm.weight,
            cos,
            sin,
            self.w_kc,
            k_cache,
            v_cache,
            slot_mapping,
            quant_scale0=self.qkv_a_proj.input_scale,
            quant_offset0=self.qkv_a_proj_input_offset,
            bias0=self.qkv_a_proj_quant_bias_kvq,
            quant_scale1=self.q_b_proj.input_scale,
            quant_offset1=self.q_b_proj_input_offset,
            bias1=self.q_b_proj_quant_bias,
            cache_mode="nzcache" if is_fia_nz() else "krope_ctkv",
            quant_mode="per_tensor_quant_asymm",
            q_out0=q_nope_out,
            kv_cache_out0=k_cache,
            q_out1=q_rope_out,
            kv_cache_out1=v_cache,
        )

        if is_fia_nz():
            k_cache = k_cache.view(kv_shape)
            v_cache = v_cache.view(kv_rope_shape)

        return (
            q_rope_out,
            v_cache,
            q_nope_out,
            k_cache,
            forward_batch,
            zero_allocator,
            positions,
        )

    def forward_mlaprolog(self, positions, hidden_states, forward_batch):
        if not self.has_preprocess_weights:
            self.mlaprolog_preprocess_weight()
            self.has_preprocess_weights = True
        if self.no_rope_mlaprolog is not None:
            self.cos = self.sin = None
        else:
            self.cos, self.sin = self.get_sin_cos(positions)
        k_cache, v_cache, slot_mapping = self.get_kv_cache_and_cache_idx(forward_batch)
        pool = get_token_to_kv_pool()
        packed = pool.dsa_kv_cache_store_fp8
        packed_int8 = packed and k_cache.dtype == torch.int8
        if packed_int8 and self.weight_quant_mode != 2:
            raise RuntimeError(
                "Packed INT8 KV with MLAProlog requires dynamic INT8 QKV-A and "
                "Q-B weights; use BF16 draft KV for BF16 draft weights"
            )
        if packed and not packed_int8 and self.weight_quant_mode != 3:
            raise RuntimeError(
                "Packed FP8 KV with MLAProlog requires MXFP8 QKV-A and Q-B weights; "
                "use BF16 draft KV for BF16 draft weights"
            )
        token_x = hidden_states
        if isinstance(hidden_states, tuple):
            if self.weight_quant_mode != 3:
                raise ValueError("Prequantized MLAProlog input requires MXFP8 weights")
            token_x, token_x_scale = hidden_states
            token_x_scale = token_x_scale.contiguous().reshape(token_x.shape[0], -1)
        elif self.weight_quant_mode == 2:
            if any(
                t.dtype != torch.bfloat16 for t in (hidden_states, v_cache, self.w_kc)
            ) or k_cache.dtype != (torch.int8 if packed_int8 else torch.bfloat16):
                raise RuntimeError(
                    "Dynamic INT8 MLAProlog requires BF16 activations and "
                    "BF16 or packed INT8 KV cache"
                )
            token_x, token_x_scale = dynamic_quant(hidden_states.contiguous())
        elif self.weight_quant_mode == 3:
            token_x, token_x_scale = dynamic_mx_quant(
                hidden_states.reshape(-1, hidden_states.shape[-1]).contiguous(),
                axis=1,
                dst_type=torch.float8_e4m3fn,
                block_size=32,
                scale_alg=None,
            )
            token_x_scale = token_x_scale.contiguous().reshape(token_x.shape[0], -1)
        mla_prolog_input_args = {
            "token_x": token_x,
            "weight_dq": self.q_a_proj_weight,
            "weight_uq_qr": self.q_b_proj_weight,
            "weight_uk": self.w_kc,
            "weight_dkv_kr": self.kv_a_proj_weight,
            "rmsnorm_gamma_cq": self.q_a_layernorm.weight,
            "rmsnorm_gamma_ckv": self.kv_a_layernorm.weight,
            "rope_sin": self.sin,
            "rope_cos": self.cos,
            "kv_cache": k_cache,
            "kr_cache": v_cache,
            "cache_index": slot_mapping.to(dtype=torch.int64),
            "rmsnorm_epsilon_cq": self.q_a_layernorm.variance_epsilon,
            "rmsnorm_epsilon_ckv": self.kv_a_layernorm.variance_epsilon,
            "cache_mode": "PA_BSND" if packed or not is_fia_nz() else "PA_NZ",
            "query_norm_flag": True,
            "weight_quant_mode": self.weight_quant_mode,
        }
        if self.is_npu_arch35 and pool.index_head_dim is not None:
            mla_prolog_input_args.update(
                kv_cache_quant_mode=3 if packed else 0,
                query_quant_mode=0,
            )
        if self.weight_quant_mode == 2:
            mla_prolog_input_args.update(
                dequant_scale_x=token_x_scale.float().view(-1, 1),
                dequant_scale_w_dq=self.qkv_a_proj_scale_q,
                dequant_scale_w_dkv_kr=self.qkv_a_proj_scale_kv,
                dequant_scale_w_uq_qr=self.q_b_proj_scale,
                kv_cache_quant_mode=3 if packed else 0,
                query_quant_mode=0,
            )
        elif self.weight_quant_mode == 3:
            mla_prolog_input_args.update(
                dequant_scale_w_dq=self.qkv_a_proj_scale_q,
                dequant_scale_w_dkv_kr=self.qkv_a_proj_scale_kv,
                dequant_scale_w_uq_qr=self.q_b_proj_scale,
                dequant_scale_x=token_x_scale.view(torch.float8_e8m0fnu),
                kc_scale=1.0,
                qc_qr_scale=1.0,
                quant_scale_ckv=None,
            )
        elif self.weight_quant_mode == 1:
            mla_prolog_input_args["dequant_scale_w_uq_qr"] = self.q_b_proj_weight_scale
        if packed:
            mla_prolog_input_args.update(
                ckvkr_repo_mode=1,
                quant_scale_repo_mode=1,
                # The pool's record tile, with a fallback for pool objects
                # that do not carry the attribute.
                tile_size=getattr(pool, "quant_block_size", None)
                or DSA_KV_QUANT_BLOCK_SIZE,
            )
            if packed_int8:
                mla_prolog_input_args["k_nope_clip_alpha"] = self.k_nope_clip_alpha
        if self.kv_quant_scheme is not None:
            mla_prolog_input_args.update(
                kv_cache_quant_mode=1,
                query_quant_mode=1,
                quant_scale_ckv=self.kv_quant_scheme.k_inv_scale.view(1),
                query_norm_flag=False,
            )
        mlaprolog = self.no_rope_mlaprolog or mla_prolog_v3
        q_nope, q_pe, dequant_scale_q_nope, qr, dequant_q_norm = mlaprolog(
            **mla_prolog_input_args
        )
        if self.weight_quant_mode == 0:
            dequant_q_norm = None
        elif self.weight_quant_mode in (1, 2):
            dequant_q_norm = dequant_q_norm.view(hidden_states.shape[0])
        if self.weight_quant_mode == 2 and q_nope.dtype != torch.bfloat16:
            raise RuntimeError(
                "This torch_npu/CANN MLAProlog implementation does not return BF16 "
                "query for weight_quant_mode=2, "
                f"kv_cache_quant_mode={mla_prolog_input_args['kv_cache_quant_mode']}"
            )
        return (
            q_pe,
            v_cache,
            q_nope,
            k_cache,
            qr,
            forward_batch,
            positions,
            dequant_q_norm,
            dequant_scale_q_nope,
        )

    def uses_mlaprolog(self) -> bool:
        _is_dsa_mlaprolog = (
            self.weight_quant_mode == 2
            and get_token_to_kv_pool().index_head_dim is not None
        )
        return (
            self.is_npu_arch35
            or (self.no_rope_mlaprolog is not None and self.weight_quant_mode in (0, 2))
            or _is_dsa_mlaprolog
            or (
                hasattr(self.quant_config, "ignore")
                and any(
                    re.fullmatch(r".*kv_b_proj", l) for l in self.quant_config.ignore
                )
                # Other ModelSlim projections retain the legacy MLAPO path.
                and not (
                    hasattr(self.qkv_a_proj.quant_method, "quantization_config")
                    and self.qkv_a_proj.quant_method.quantization_config.get_name()
                    == "modelslim"
                )
            )
        )

    def forward(
        self,
        positions,
        hidden_states,
        forward_batch,
        zero_allocator,
        *,
        return_q_descale=False,
    ):
        # assert self.quant_config and self.quant_config.get_name() == "modelslim"
        # route by `qkv_a_proj` quant type as MTP layers can be unquantized
        _is_w8a8 = (
            hasattr(self.qkv_a_proj.quant_method, "quantization_config")
            and self.qkv_a_proj.quant_method.quantization_config.get_name()
            == "modelslim"
        )
        # with the mlaprolog enabled, the kv_b_proj layers are unquantized
        _is_mlaprolog = self.uses_mlaprolog()
        packed = getattr(get_token_to_kv_pool(), "dsa_kv_cache_store_fp8", False)
        if packed and not _is_mlaprolog:
            raise RuntimeError(
                "Packed KV cache requires MLAProlog preprocessing; the legacy "
                "MLAPO and RMSNorm cache paths cannot write packed records. "
                "Unset SGLANG_NPU_USE_MLAPO or use BF16 KV cache."
            )
        q_descale = None
        if _is_w8a8 and not _is_mlaprolog:
            result = self.forward_mlapo(
                positions, hidden_states, forward_batch, zero_allocator
            )
        elif _is_mlaprolog:
            result = self.forward_mlaprolog(positions, hidden_states, forward_batch)
            result, q_descale = result[:-1], result[-1]
        else:
            result = self.forward_absorb_prepare_npu_rms_norm_cache(
                positions, hidden_states, forward_batch, zero_allocator
            )
        # Existing callers keep the original 7/8-item result.
        return (result, q_descale) if return_q_descale else result
