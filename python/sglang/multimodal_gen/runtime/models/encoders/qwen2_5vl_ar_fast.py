# SPDX-License-Identifier: Apache-2.0
"""Hopper SM90 CUDA-graphed single-token AR decode fast path for Qwen2.5-VL."""

from __future__ import annotations

import os
import threading
import weakref
from typing import Any, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from sglang.kernels.arch import current_arch
from sglang.multimodal_gen.configs.sample.sampling_params import quality_allows
from sglang.multimodal_gen.runtime.models.encoders.qwen_vl_rope import (
    apply_qwen_vl_text_rope,
)
from sglang.multimodal_gen.runtime.platforms import current_platform
from sglang.multimodal_gen.runtime.utils.logging_utils import init_logger
from sglang.srt.layers.layernorm import RMSNorm

logger = init_logger(__name__)

_MAX_EOS_TOKENS = 16
_ARGMAX_NUM_BLOCKS = 256

_EXT_LOCK = threading.Lock()
_EXT_CACHE: dict[tuple[int, int], Any] = {}
_RUNNER_CACHE: weakref.WeakKeyDictionary[nn.Module, "_Qwen25VLFastARRunner"] = (
    weakref.WeakKeyDictionary()
)


def _get_cuda_ext(device: torch.device) -> Any | None:
    """Lazily compile and cache the Qwen2.5-VL AR CUDA extension for ``device``."""
    if not current_arch().is_sm(9, 0):
        return None
    cap = torch.cuda.get_device_capability(device)
    if cap != (9, 0):
        return None
    cached = _EXT_CACHE.get(cap)
    if cached is not None:
        return cached

    with _EXT_LOCK:
        cached = _EXT_CACHE.get(cap)
        if cached is not None:
            return cached
        try:
            from torch.utils.cpp_extension import load

            cu_path = os.path.join(os.path.dirname(__file__), "qwen2_5vl_ar_cuda.cu")
            arch_suffix = "a" if cap == (9, 0) else ""
            arch_tag = f"{cap[0]}{cap[1]}{arch_suffix}"
            ext = load(
                name=f"qwen2_5vl_ar_cuda_sm{arch_tag}",
                sources=[cu_path],
                extra_cuda_cflags=[
                    "-O3",
                    "--use_fast_math",
                    f"-gencode=arch=compute_{arch_tag},code=sm_{arch_tag}",
                ],
                verbose=False,
            )
            _EXT_CACHE[cap] = ext
            return ext
        except Exception as exc:
            logger.debug(
                "Qwen2.5-VL AR CUDA extension unavailable on SM%s.%s; falling back: %s",
                cap[0],
                cap[1],
                exc,
            )
            return None


def _has_forward_hooks(module: nn.Module) -> bool:
    return bool(
        getattr(module, "_forward_hooks", None)
        or getattr(module, "_forward_pre_hooks", None)
    )


def _is_plain_bf16_linear(mod: Any, device: torch.device, *, allow_bias: bool) -> bool:
    if not isinstance(mod, nn.Module) or _has_forward_hooks(mod):
        return False
    if hasattr(mod, "lora_A") or hasattr(mod, "base_layer"):
        return False
    quant_method = getattr(mod, "quant_method", None)
    if (
        quant_method is not None
        and type(quant_method).__name__ != "UnquantizedLinearMethod"
    ):
        return False
    w = getattr(mod, "weight", None)
    if (
        not isinstance(w, torch.Tensor)
        or not w.is_cuda
        or w.device != device
        or w.dtype != torch.bfloat16
        or w.ndim != 2
        or not w.is_contiguous()
    ):
        return False
    b = getattr(mod, "bias", None)
    if b is not None:
        if not allow_bias:
            return False
        if (
            not isinstance(b, torch.Tensor)
            or not b.is_cuda
            or b.device != device
            or b.dtype != torch.bfloat16
            or b.ndim != 1
            or b.shape[0] != w.shape[0]
            or not b.is_contiguous()
        ):
            return False
    return True


def _is_plain_rmsnorm(mod: Any, device: torch.device) -> bool:
    if type(mod) is not RMSNorm or _has_forward_hooks(mod):
        return False
    if not getattr(mod, "cast_x_before_out_mul", False):
        return False
    if getattr(mod, "variance_size_override", None) is not None:
        return False
    if getattr(mod, "override_orig_dtype", None) is not None:
        return False
    w = getattr(mod, "weight", None)
    return (
        isinstance(w, torch.Tensor)
        and w.is_cuda
        and w.device == device
        and w.dtype == torch.bfloat16
        and w.ndim == 1
        and w.is_contiguous()
    )


def _extract_gate_up_weights(
    mlp: nn.Module,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    if getattr(mlp, "fuse_gate_up", False):
        proj = getattr(mlp, "gate_up_proj", None)
        if proj is None:
            return None
        w = proj.weight
        inter = w.shape[0] // 2
        return w[:inter], w[inter:]
    gate_proj = getattr(mlp, "gate_proj", None)
    up_proj = getattr(mlp, "up_proj", None)
    if gate_proj is None or up_proj is None:
        return None
    return gate_proj.weight, up_proj.weight


def _can_use_fast_ar(
    model: Any,
    input_ids: torch.LongTensor,
    attention_mask: Optional[torch.Tensor],
    max_new_tokens: int,
    do_sample: bool,
    top_k: int,
    eos_token_ids: list[int],
    quality: str,
) -> bool:
    if not quality_allows(quality, "lossless"):
        return False
    if not current_platform.is_cuda() or not current_arch().is_sm(9, 0):
        return False
    if torch.is_grad_enabled():
        return False
    if not isinstance(model, nn.Module) or model.training:
        return False
    if not (not do_sample or top_k == 1):
        return False
    if max_new_tokens <= 0 or len(eos_token_ids) > _MAX_EOS_TOKENS:
        return False
    if (
        not isinstance(input_ids, torch.Tensor)
        or input_ids.ndim != 2
        or input_ids.shape[0] != 1
        or input_ids.shape[1] == 0
        or not input_ids.is_cuda
    ):
        return False
    if attention_mask is not None:
        if (
            not isinstance(attention_mask, torch.Tensor)
            or attention_mask.shape != input_ids.shape
            or not bool(attention_mask.all().item())
        ):
            return False

    # Require Hopper SM90 CUDA and sgl_fa3.
    device = input_ids.device
    if torch.cuda.get_device_capability(device) != (9, 0):
        return False
    try:
        import sgl_fa3

        if not sgl_fa3.is_fa3_supported():
            return False
    except Exception:
        return False

    # Import exact classes lazily to avoid circular imports.
    from sglang.multimodal_gen.runtime.models.encoders.qwen2_5vl import (
        Qwen2_5_VLAttention,
        Qwen2_5_VLDecoderLayer,
        Qwen2_5_VLForConditionalGeneration,
        Qwen2_5_VLModel,
        Qwen2_5_VLTextModel,
    )

    if type(model) is not Qwen2_5_VLForConditionalGeneration:
        return False
    if _has_forward_hooks(model):
        return False

    inner_model = getattr(model, "model", None)
    lm = getattr(inner_model, "language_model", None)
    lm_head = getattr(model, "lm_head", None)
    if (
        type(inner_model) is not Qwen2_5_VLModel
        or type(lm) is not Qwen2_5_VLTextModel
        or type(lm_head) is not nn.Linear
    ):
        return False
    if (
        _has_forward_hooks(inner_model)
        or _has_forward_hooks(lm)
        or not _is_plain_bf16_linear(lm_head, device, allow_bias=True)
    ):
        return False

    if getattr(lm, "has_sliding_layers", False):
        return False

    embed_tokens = getattr(lm, "embed_tokens", None)
    final_norm = getattr(lm, "norm", None)
    layers = getattr(lm, "layers", None)
    text_cfg = getattr(lm, "config", None)
    if (
        embed_tokens is None
        or _has_forward_hooks(embed_tokens)
        or not _is_plain_rmsnorm(final_norm, device)
        or layers is None
        or len(layers) == 0
        or text_cfg is None
    ):
        return False

    # Require single-rank unsharded embeddings (TP == 1).
    if getattr(embed_tokens, "tp_size", 1) != 1:
        return False
    emb_w = getattr(embed_tokens, "weight", None)
    if (
        not isinstance(emb_w, torch.Tensor)
        or not emb_w.is_cuda
        or emb_w.device != device
        or emb_w.dtype != torch.bfloat16
        or emb_w.ndim != 2
        or not emb_w.is_contiguous()
    ):
        return False

    hidden_size = int(text_cfg.hidden_size)
    intermediate_size = int(text_cfg.intermediate_size)
    vocab_size = int(lm_head.weight.shape[0])
    if (
        hidden_size % 8 != 0
        or intermediate_size % 8 != 0
        or emb_w.shape[1] != hidden_size
        or lm_head.weight.shape[1] != hidden_size
        or vocab_size <= 0
    ):
        return False

    prompt_len = int(input_ids.shape[1])
    if prompt_len + max_new_tokens > int(text_cfg.max_position_embeddings):
        return False

    for layer in layers:
        if type(layer) is not Qwen2_5_VLDecoderLayer or _has_forward_hooks(layer):
            return False
        if not _is_plain_rmsnorm(
            layer.input_layernorm, device
        ) or not _is_plain_rmsnorm(layer.post_attention_layernorm, device):
            return False
        attn = layer.self_attn
        if (
            type(attn) is not Qwen2_5_VLAttention
            or _has_forward_hooks(attn)
            or attn.use_tensor_parallel
            or attn.sliding_window is not None
        ):
            return False
        if (
            attn.head_dim <= 0
            or attn.head_dim > 1024
            or (attn.head_dim & 1) != 0
            or not getattr(attn.rotary_emb, "is_neox_style", False)
            or getattr(attn.rotary_emb, "rotary_dim", -1) != attn.head_dim
            or getattr(attn.rotary_emb, "cos_sin_cache", None) is None
        ):
            return False
        if not (
            _is_plain_bf16_linear(attn.q_proj, device, allow_bias=True)
            and _is_plain_bf16_linear(attn.k_proj, device, allow_bias=True)
            and _is_plain_bf16_linear(attn.v_proj, device, allow_bias=True)
            and _is_plain_bf16_linear(attn.o_proj, device, allow_bias=False)
        ):
            return False
        mlp = layer.mlp
        if _has_forward_hooks(mlp) or getattr(mlp, "hidden_act", None) != "silu":
            return False
        tp_group = getattr(mlp, "tp_group", None)
        if tp_group is not None and getattr(tp_group, "world_size", 1) != 1:
            return False
        if not _is_plain_bf16_linear(mlp.down_proj, device, allow_bias=False):
            return False
        if getattr(mlp, "fuse_gate_up", False):
            if not _is_plain_bf16_linear(mlp.gate_up_proj, device, allow_bias=False):
                return False
        else:
            if not (
                _is_plain_bf16_linear(mlp.gate_proj, device, allow_bias=False)
                and _is_plain_bf16_linear(mlp.up_proj, device, allow_bias=False)
            ):
                return False

    return True


def _collect_weight_signature(model: nn.Module) -> tuple[tuple[int, int], ...]:
    lm = model.model.language_model
    sig: list[tuple[int, int]] = [
        (lm.embed_tokens.weight.data_ptr(), lm.embed_tokens.weight._version),
        (lm.norm.weight.data_ptr(), lm.norm.weight._version),
        (model.lm_head.weight.data_ptr(), model.lm_head.weight._version),
    ]
    if model.lm_head.bias is not None:
        sig.append((model.lm_head.bias.data_ptr(), model.lm_head.bias._version))
    for layer in lm.layers:
        attn = layer.self_attn
        mlp = layer.mlp
        gate_up = _extract_gate_up_weights(mlp)
        assert gate_up is not None
        wg, wu = gate_up
        for t in (
            layer.input_layernorm.weight,
            layer.post_attention_layernorm.weight,
            attn.q_proj.weight,
            attn.q_proj.bias,
            attn.k_proj.weight,
            attn.k_proj.bias,
            attn.v_proj.weight,
            attn.v_proj.bias,
            attn.o_proj.weight,
            wg,
            wu,
            mlp.down_proj.weight,
        ):
            if t is not None:
                sig.append((t.data_ptr(), t._version))
    return tuple(sig)


class _Qwen25VLFastARRunner:
    """Reusable per-model Hopper CUDA-graphed single-token AR runner."""

    def __init__(
        self, model: nn.Module, ext: Any, device: torch.device, max_kv_len: int
    ) -> None:
        self.model = model
        self.ext = ext
        self.device = device
        self.lm = model.model.language_model
        self.layers = self.lm.layers
        self.text_cfg = self.lm.config

        self.num_layers = len(self.layers)
        self.hidden_size = int(self.text_cfg.hidden_size)
        self.intermediate_size = int(self.text_cfg.intermediate_size)
        self.vocab_size = int(model.lm_head.weight.shape[0])
        self.eps = float(self.text_cfg.rms_norm_eps)

        attn0 = self.layers[0].self_attn
        self.num_heads = int(attn0.num_heads)
        self.num_kv_heads = int(attn0.num_key_value_heads)
        self.head_dim = int(attn0.head_dim)
        self.scaling = float(attn0.scaling)
        self.q_size = self.num_heads * self.head_dim
        self.kv_size = self.num_kv_heads * self.head_dim

        # Contiguous FP32 copy of cos_sin_cache on GPU (shared across all layers).
        cs = attn0.rotary_emb.cos_sin_cache.to(
            device=device, dtype=torch.float32
        ).contiguous()
        self.cos_sin_cache_f32 = cs

        self.max_kv_len = 0
        self.graph: torch.cuda.CUDAGraph | None = None
        self.weight_sig: tuple[tuple[int, int], ...] | None = None

        self._allocate_and_capture(max_kv_len)

    def _allocate_and_capture(self, max_kv_len: int) -> None:
        import sgl_fa3

        self.max_kv_len = max_kv_len
        dev = self.device
        bf16 = torch.bfloat16

        # Static KV cache for all layers: [1, max_kv_len, Hkv, D].
        self.k_caches = [
            torch.zeros(
                (1, max_kv_len, self.num_kv_heads, self.head_dim),
                device=dev,
                dtype=bf16,
            )
            for _ in range(self.num_layers)
        ]
        self.v_caches = [
            torch.zeros(
                (1, max_kv_len, self.num_kv_heads, self.head_dim),
                device=dev,
                dtype=bf16,
            )
            for _ in range(self.num_layers)
        ]

        # Static single-token scratch buffers.
        self.residual = torch.empty(self.hidden_size, device=dev, dtype=bf16)
        self.x_norm = torch.empty(self.hidden_size, device=dev, dtype=bf16)
        self.qkv_buf = torch.empty(
            self.q_size + 2 * self.kv_size, device=dev, dtype=bf16
        )
        self.q_buf = torch.empty(
            (1, 1, self.num_heads, self.head_dim), device=dev, dtype=bf16
        )
        self.attn_out = torch.empty(
            (1, 1, self.num_heads, self.head_dim), device=dev, dtype=bf16
        )
        self.attn_out_flat = self.attn_out.view(self.q_size)
        self.proj_buf = torch.empty(self.hidden_size, device=dev, dtype=bf16)
        self.mlp_act_buf = torch.empty(self.intermediate_size, device=dev, dtype=bf16)
        self.logits_f32 = torch.empty(self.vocab_size, device=dev, dtype=torch.float32)

        # Static decode state & argmax reduction buffers.
        self.seen_mask = torch.zeros(self.vocab_size, device=dev, dtype=torch.uint8)
        self.penalty_buf = torch.ones(1, device=dev, dtype=torch.float32)
        self.block_vals = torch.empty(
            _ARGMAX_NUM_BLOCKS, device=dev, dtype=torch.float32
        )
        self.block_idxs = torch.empty(_ARGMAX_NUM_BLOCKS, device=dev, dtype=torch.int32)
        self.cur_token = torch.zeros(1, device=dev, dtype=torch.int64)
        self.output_ids = torch.empty(max_kv_len, device=dev, dtype=torch.int64)
        self.step_idx = torch.zeros(1, device=dev, dtype=torch.int32)
        self.cache_pos = torch.zeros(1, device=dev, dtype=torch.int32)
        self.rope_pos = torch.zeros(1, device=dev, dtype=torch.int32)
        self.seqlens = torch.ones(1, device=dev, dtype=torch.int32)
        self.eos_tokens_buf = torch.zeros(
            _MAX_EOS_TOKENS, device=dev, dtype=torch.int32
        )
        self.num_eos_buf = torch.zeros(1, device=dev, dtype=torch.int32)
        self.eos_step = torch.full((1,), -1, device=dev, dtype=torch.int32)
        self.prefill_seqlens = torch.ones(1, device=dev, dtype=torch.int32)

        # Extract layer weight references (zero-copy).
        embed_w = self.lm.embed_tokens.weight
        final_norm_w = self.lm.norm.weight
        lm_head_w = self.model.lm_head.weight
        lm_head_b = self.model.lm_head.bias
        layer_specs = []
        for idx, layer in enumerate(self.layers):
            attn = layer.self_attn
            mlp = layer.mlp
            gate_up = _extract_gate_up_weights(mlp)
            assert gate_up is not None
            wg, wu = gate_up
            next_norm_w = (
                self.layers[idx + 1].input_layernorm.weight
                if idx + 1 < self.num_layers
                else final_norm_w
            )
            layer_specs.append(
                (
                    attn.q_proj.weight,
                    attn.q_proj.bias,
                    attn.k_proj.weight,
                    attn.k_proj.bias,
                    attn.v_proj.weight,
                    attn.v_proj.bias,
                    attn.o_proj.weight,
                    layer.post_attention_layernorm.weight,
                    wg,
                    wu,
                    mlp.down_proj.weight,
                    next_norm_w,
                    self.k_caches[idx],
                    self.v_caches[idx],
                )
            )
        layer0_in_norm_w = self.layers[0].input_layernorm.weight
        ext = self.ext

        def _decode_step() -> None:
            ext.fused_embed_rmsnorm(
                self.cur_token,
                embed_w,
                layer0_in_norm_w,
                self.residual,
                self.x_norm,
                self.eps,
            )
            for (
                wq,
                bq,
                wk,
                bk,
                wv,
                bv,
                wo,
                post_norm_w,
                wg,
                wu,
                wdown,
                next_norm_w,
                kc,
                vc,
            ) in layer_specs:
                ext.bf16_qkv_gemv_out(self.x_norm, wq, bq, wk, bk, wv, bv, self.qkv_buf)
                ext.fused_neox_rope_kv_write(
                    self.qkv_buf,
                    self.cos_sin_cache_f32,
                    self.rope_pos,
                    self.cache_pos,
                    self.q_buf,
                    kc,
                    vc,
                    self.num_heads,
                    self.num_kv_heads,
                    self.head_dim,
                )
                sgl_fa3.flash_attn_with_kvcache(
                    self.q_buf,
                    kc,
                    vc,
                    cache_seqlens=self.seqlens,
                    causal=True,
                    softmax_scale=self.scaling,
                    out=self.attn_out,
                )
                ext.bf16_gemv_out(self.attn_out_flat, wo, None, self.proj_buf)
                ext.fused_add_rmsnorm(
                    self.proj_buf,
                    self.residual,
                    post_norm_w,
                    self.x_norm,
                    self.eps,
                )
                ext.bf16_dual_gate_up_swiglu_out(self.x_norm, wg, wu, self.mlp_act_buf)
                ext.bf16_gemv_out(self.mlp_act_buf, wdown, None, self.proj_buf)
                ext.fused_add_rmsnorm(
                    self.proj_buf,
                    self.residual,
                    next_norm_w,
                    self.x_norm,
                    self.eps,
                )
            ext.bf16_gemv_f32out(self.x_norm, lm_head_w, lm_head_b, self.logits_f32)
            ext.fused_rep_penalty_argmax_advance(
                self.logits_f32,
                self.seen_mask,
                self.penalty_buf,
                self.block_vals,
                self.block_idxs,
                self.cur_token,
                self.output_ids,
                self.step_idx,
                self.cache_pos,
                self.rope_pos,
                self.seqlens,
                self.eos_tokens_buf,
                self.num_eos_buf,
                self.eos_step,
            )

        # Warm up and capture monolithic single-token CUDA graph on a side stream.
        capture_stream = torch.cuda.Stream(device=dev)
        capture_stream.wait_stream(torch.cuda.current_stream(dev))
        with torch.cuda.stream(capture_stream):
            for _ in range(2):
                self.cur_token.zero_()
                self.step_idx.zero_()
                self.cache_pos.zero_()
                self.rope_pos.zero_()
                self.seqlens.fill_(1)
                self.eos_step.fill_(-1)
                self.seen_mask.zero_()
                _decode_step()
        torch.cuda.current_stream(dev).wait_stream(capture_stream)

        graph = torch.cuda.CUDAGraph()
        self.cur_token.zero_()
        self.step_idx.zero_()
        self.cache_pos.zero_()
        self.rope_pos.zero_()
        self.seqlens.fill_(1)
        self.eos_step.fill_(-1)
        self.seen_mask.zero_()
        with torch.cuda.graph(graph, stream=capture_stream):
            _decode_step()
        torch.cuda.current_stream(dev).wait_stream(capture_stream)

        self.graph = graph
        self.weight_sig = _collect_weight_signature(self.model)

    def ensure_ready(self, needed_kv_len: int) -> None:
        sig = _collect_weight_signature(self.model)
        if (
            needed_kv_len > self.max_kv_len
            or sig != self.weight_sig
            or self.graph is None
        ):
            new_cap = max(
                self.max_kv_len,
                max(3072, ((needed_kv_len + 511) // 512) * 512),
            )
            self._allocate_and_capture(new_cap)

    def generate(
        self,
        input_ids: torch.LongTensor,
        attention_mask: Optional[torch.Tensor],
        *,
        max_new_tokens: int,
        pixel_values: Optional[torch.Tensor],
        pixel_values_videos: Optional[torch.FloatTensor],
        image_grid_thw: Optional[torch.LongTensor],
        video_grid_thw: Optional[torch.LongTensor],
        second_per_grid_ts: Optional[torch.Tensor],
        repetition_penalty: float,
        eos_token_ids: list[int],
    ) -> Optional[torch.LongTensor]:
        import sgl_fa3

        prompt_len = int(input_ids.shape[1])
        self.ensure_ready(prompt_len + max_new_tokens)

        inner_model = self.model.model
        is_multimodal = pixel_values is not None or pixel_values_videos is not None

        # Build prefill inputs_embeds & 3D MRoPE position_ids.
        if is_multimodal:
            inputs_embeds = inner_model.get_input_embeddings()(input_ids)
            if pixel_values is not None:
                image_embeds = inner_model.get_image_features(
                    pixel_values, image_grid_thw
                )
                image_embeds = torch.cat(image_embeds, dim=0).to(
                    inputs_embeds.device, inputs_embeds.dtype
                )
                image_mask, _ = inner_model.get_placeholder_mask(
                    input_ids,
                    inputs_embeds=inputs_embeds,
                    image_features=image_embeds,
                )
                inputs_embeds = inputs_embeds.masked_scatter(image_mask, image_embeds)
            if pixel_values_videos is not None:
                video_embeds = inner_model.get_video_features(
                    pixel_values_videos, video_grid_thw
                )
                video_embeds = torch.cat(video_embeds, dim=0).to(
                    inputs_embeds.device, inputs_embeds.dtype
                )
                _, video_mask = inner_model.get_placeholder_mask(
                    input_ids,
                    inputs_embeds=inputs_embeds,
                    video_features=video_embeds,
                )
                inputs_embeds = inputs_embeds.masked_scatter(video_mask, video_embeds)
            position_ids, rope_deltas = inner_model.get_rope_index(
                input_ids,
                image_grid_thw,
                video_grid_thw,
                second_per_grid_ts=second_per_grid_ts,
                attention_mask=attention_mask,
            )
            inner_model.rope_deltas = rope_deltas
            rope_delta_int = int(rope_deltas.reshape(-1)[0].item())
            if (
                prompt_len + max_new_tokens + max(rope_delta_int, 0)
                > self.cos_sin_cache_f32.shape[0]
            ):
                return None
            hidden_states = inputs_embeds
            pos_ids = position_ids
        else:
            rope_deltas = torch.zeros((1, 1), dtype=input_ids.dtype, device=self.device)
            inner_model.rope_deltas = rope_deltas
            rope_delta_int = 0
            hidden_states = self.lm.embed_tokens(input_ids)
            pos_ids = (
                torch.arange(
                    prompt_len,
                    device=self.device,
                    dtype=torch.long,
                )
                .view(1, 1, -1)
                .expand(3, 1, -1)
            )
        self.prefill_seqlens.fill_(prompt_len)

        # Prefill prompt [0 : prompt_len] into static KV caches via FA3.
        for idx, layer in enumerate(self.layers):
            residual = hidden_states
            h_norm = layer.input_layernorm(hidden_states)
            attn = layer.self_attn
            q = F.linear(h_norm, attn.q_proj.weight, attn.q_proj.bias).view(
                1, prompt_len, self.num_heads, self.head_dim
            )
            k = F.linear(h_norm, attn.k_proj.weight, attn.k_proj.bias).view(
                1, prompt_len, self.num_kv_heads, self.head_dim
            )
            v = F.linear(h_norm, attn.v_proj.weight, attn.v_proj.bias).view(
                1, prompt_len, self.num_kv_heads, self.head_dim
            )
            q_t, k_t = apply_qwen_vl_text_rope(
                attn.rotary_emb,
                pos_ids,
                q.transpose(1, 2),
                k.transpose(1, 2),
            )
            q_rot = q_t.transpose(1, 2).contiguous()
            k_rot = k_t.transpose(1, 2)
            self.k_caches[idx][:, :prompt_len].copy_(k_rot)
            self.v_caches[idx][:, :prompt_len].copy_(v)
            attn_out = sgl_fa3.flash_attn_with_kvcache(
                q_rot,
                self.k_caches[idx],
                self.v_caches[idx],
                cache_seqlens=self.prefill_seqlens,
                causal=True,
                softmax_scale=self.scaling,
            )
            hidden_states = residual + F.linear(
                attn_out.reshape(1, prompt_len, self.q_size),
                attn.o_proj.weight,
                None,
            )

            residual = hidden_states
            h_mlp = layer.post_attention_layernorm(hidden_states)
            mlp = layer.mlp
            gate_up = _extract_gate_up_weights(mlp)
            assert gate_up is not None
            wg, wu = gate_up
            gate = F.linear(h_mlp, wg, None)
            up = F.linear(h_mlp, wu, None)
            hidden_states = residual + F.linear(
                F.silu(gate) * up, mlp.down_proj.weight, None
            )

        # Final norm + first-token logits & selection on GPU.
        last_h = self.lm.norm(hidden_states[:, -1:, :]).reshape(-1).contiguous()
        self.ext.bf16_gemv_f32out(
            last_h,
            self.model.lm_head.weight,
            self.model.lm_head.bias,
            self.logits_f32,
        )

        # Initialize GPU decode state & repetition-penalty seen mask.
        self.seen_mask.zero_()
        if repetition_penalty != 1.0:
            self.seen_mask.scatter_(0, input_ids[0].to(torch.int64), 1)
        self.penalty_buf.fill_(float(repetition_penalty))
        n_eos = len(eos_token_ids)
        if n_eos > 0:
            self.eos_tokens_buf[:n_eos].copy_(
                torch.tensor(eos_token_ids, dtype=torch.int32, device="cpu"),
                non_blocking=True,
            )
        self.num_eos_buf.fill_(n_eos)
        self.step_idx.zero_()
        self.cache_pos.fill_(prompt_len - 1)
        self.rope_pos.fill_(prompt_len + rope_delta_int - 1)
        self.seqlens.fill_(prompt_len)
        self.eos_step.fill_(-1)

        self.ext.fused_rep_penalty_argmax_advance(
            self.logits_f32,
            self.seen_mask,
            self.penalty_buf,
            self.block_vals,
            self.block_idxs,
            self.cur_token,
            self.output_ids,
            self.step_idx,
            self.cache_pos,
            self.rope_pos,
            self.seqlens,
            self.eos_tokens_buf,
            self.num_eos_buf,
            self.eos_step,
        )

        # Replay monolithic CUDA graph until EOS or max_new_tokens.
        if n_eos == 0:
            for _ in range(max_new_tokens - 1):
                self.graph.replay()
            n_generated = max_new_tokens
        else:
            n_generated = 1
            if int(self.eos_step.item()) < 0:
                for _ in range(max_new_tokens - 1):
                    self.graph.replay()
                    n_generated += 1
                    if int(self.eos_step.item()) >= 0:
                        break

        return torch.cat(
            [input_ids, self.output_ids[:n_generated].to(input_ids.dtype).unsqueeze(0)],
            dim=-1,
        )


def maybe_generate_qwen2_5vl_fast(
    *,
    model: Any,
    input_ids: torch.LongTensor,
    attention_mask: Optional[torch.Tensor],
    max_new_tokens: int,
    pixel_values: Optional[torch.Tensor],
    pixel_values_videos: Optional[torch.FloatTensor],
    image_grid_thw: Optional[torch.LongTensor],
    video_grid_thw: Optional[torch.LongTensor],
    second_per_grid_ts: Optional[torch.Tensor],
    do_sample: bool,
    top_k: int,
    repetition_penalty: float,
    eos_token_ids: list[int],
    quality: str = "lossless",
) -> Optional[torch.LongTensor]:
    """Run Hopper CUDA-graphed single-token AR decode for Qwen2.5-VL if eligible."""
    if not _can_use_fast_ar(
        model=model,
        input_ids=input_ids,
        attention_mask=attention_mask,
        max_new_tokens=max_new_tokens,
        do_sample=do_sample,
        top_k=top_k,
        eos_token_ids=eos_token_ids,
        quality=quality,
    ):
        return None

    device = input_ids.device
    ext = _get_cuda_ext(device)
    if ext is None:
        return None

    runner = _RUNNER_CACHE.get(model)
    needed_kv = int(input_ids.shape[1]) + max_new_tokens
    if runner is None or runner.device != device:
        initial_cap = max(3072, ((needed_kv + 511) // 512) * 512)
        runner = _Qwen25VLFastARRunner(model, ext, device, initial_cap)
        _RUNNER_CACHE[model] = runner

    return runner.generate(
        input_ids=input_ids,
        attention_mask=attention_mask,
        max_new_tokens=max_new_tokens,
        pixel_values=pixel_values,
        pixel_values_videos=pixel_values_videos,
        image_grid_thw=image_grid_thw,
        video_grid_thw=video_grid_thw,
        second_per_grid_ts=second_per_grid_ts,
        repetition_penalty=repetition_penalty,
        eos_token_ids=eos_token_ids,
    )
