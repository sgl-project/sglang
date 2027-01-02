# SPDX-License-Identifier: Apache-2.0
"""Hopper/CUDA-graphed single-token autoregressive decode fast path for GLM-Image AR."""

from __future__ import annotations

import os
import threading
import weakref
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from sglang.kernels.arch import current_arch
from sglang.multimodal_gen.configs.sample.sampling_params import quality_allows
from sglang.multimodal_gen.runtime.platforms import current_platform
from sglang.multimodal_gen.runtime.utils.logging_utils import init_logger

logger = init_logger(__name__)

_EXT_LOCK = threading.Lock()
_EXT_CACHE: dict[tuple[int, int], Any] = {}
_DECODER_CACHE: weakref.WeakKeyDictionary[nn.Module, "_GlmImageFastARDecoder"] = (
    weakref.WeakKeyDictionary()
)


def _get_cuda_ext(device: torch.device) -> Any | None:
    """Lazily compile and cache the GLM-Image AR CUDA extension for ``device``."""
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

            cu_path = os.path.join(os.path.dirname(__file__), "glm_image_ar_cuda.cu")
            arch_suffix = "a" if cap == (9, 0) else ""
            arch_tag = f"{cap[0]}{cap[1]}{arch_suffix}"
            ext = load(
                name=f"glm_image_ar_cuda_sm{arch_tag}",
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
                "GLM-Image AR CUDA extension unavailable on SM%s.%s; falling back: %s",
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


def _can_use_fast_ar(
    model: Any,
    inputs: dict[str, Any],
    max_new_tokens: int,
    quality: str,
) -> bool:
    if not quality_allows(quality, "lossless"):
        return False
    if not current_platform.is_cuda() or not current_arch().is_sm(9, 0):
        return False
    if not isinstance(model, nn.Module) or model.training:
        return False
    if max_new_tokens <= 0:
        return False
    if _has_forward_hooks(model):
        return False

    input_ids = inputs.get("input_ids")
    if (
        not isinstance(input_ids, torch.Tensor)
        or input_ids.ndim != 2
        or input_ids.shape[0] != 1
        or not input_ids.is_cuda
    ):
        return False

    # Require sgl_fa3 (SM90) and flashinfer sampling.
    try:
        import flashinfer  # noqa: F401
        import sgl_fa3

        if not sgl_fa3.is_fa3_supported():
            return False
    except Exception:
        return False

    # Validate expected GlmImageForConditionalGeneration module structure.
    inner_model = getattr(model, "model", None)
    lm = getattr(inner_model, "language_model", None)
    lm_head = getattr(model, "lm_head", None)
    gen_cfg = getattr(model, "generation_config", None)
    if (
        not isinstance(inner_model, nn.Module)
        or not isinstance(lm, nn.Module)
        or type(lm_head) is not nn.Linear
        or lm_head.bias is not None
        or gen_cfg is None
    ):
        return False

    if (
        _has_forward_hooks(inner_model)
        or _has_forward_hooks(lm)
        or _has_forward_hooks(lm_head)
    ):
        return False

    embed_tokens = getattr(lm, "embed_tokens", None)
    final_norm = getattr(lm, "norm", None)
    rotary_emb = getattr(lm, "rotary_emb", None)
    layers = getattr(lm, "layers", None)
    text_cfg = getattr(lm, "config", None)
    if (
        type(embed_tokens) is not nn.Embedding
        or final_norm is None
        or rotary_emb is None
        or layers is None
        or len(layers) == 0
        or text_cfg is None
    ):
        return False
    if _has_forward_hooks(embed_tokens) or _has_forward_hooks(final_norm):
        return False

    device = input_ids.device
    if (
        not lm_head.weight.is_cuda
        or lm_head.weight.device != device
        or lm_head.weight.dtype != torch.bfloat16
        or not lm_head.weight.is_contiguous()
        or not embed_tokens.weight.is_cuda
        or embed_tokens.weight.dtype != torch.bfloat16
        or not embed_tokens.weight.is_contiguous()
    ):
        return False

    hidden_size = int(getattr(text_cfg, "hidden_size", 0))
    num_heads = int(getattr(text_cfg, "num_attention_heads", 0))
    num_kv_heads = int(getattr(text_cfg, "num_key_value_heads", 0))
    inter_size = int(getattr(text_cfg, "intermediate_size", 0))
    if (
        hidden_size <= 0
        or hidden_size % 8 != 0
        or num_heads <= 0
        or num_kv_heads <= 0
        or num_heads % num_kv_heads != 0
        or hidden_size % num_heads != 0
        or inter_size <= 0
        or inter_size % 8 != 0
    ):
        return False
    head_dim = getattr(text_cfg, "head_dim", None) or (hidden_size // num_heads)
    if head_dim > 256 or head_dim % 8 != 0:
        return False
    if getattr(text_cfg, "hidden_act", "silu") != "silu":
        return False

    # Validate generation config sampling semantics (exact match with default GLM-Image AR).
    if getattr(gen_cfg, "num_beams", 1) not in (None, 1):
        return False
    if getattr(gen_cfg, "repetition_penalty", 1.0) not in (None, 1.0):
        return False
    if getattr(gen_cfg, "no_repeat_ngram_size", 0) not in (None, 0):
        return False
    if getattr(gen_cfg, "bad_words_ids", None) is not None:
        return False
    if getattr(gen_cfg, "suppress_tokens", None) is not None:
        return False
    if getattr(gen_cfg, "min_new_tokens", None) not in (None, 0):
        return False
    if getattr(gen_cfg, "min_length", 0) not in (None, 0):
        return False
    temperature = getattr(gen_cfg, "temperature", 1.0)
    if temperature is None:
        temperature = 1.0
    if temperature <= 0.0:
        return False
    top_p = getattr(gen_cfg, "top_p", 1.0)
    if top_p is None:
        top_p = 1.0
    if not (0.0 < top_p <= 1.0):
        return False
    top_k = getattr(gen_cfg, "top_k", None)
    vocab_size = int(lm_head.weight.shape[0])
    if top_k is not None and top_k > 0 and top_k < vocab_size:
        return False

    # Validate every decoder layer has standard contiguous BF16 nn.Linear / RMSNorm weights on device.
    for lyr in layers:
        if _has_forward_hooks(lyr):
            return False
        attn = getattr(lyr, "self_attn", None)
        mlp = getattr(lyr, "mlp", None)
        if (
            attn is None
            or mlp is None
            or _has_forward_hooks(attn)
            or _has_forward_hooks(mlp)
        ):
            return False
        for attr in ("q_proj", "k_proj", "v_proj", "o_proj"):
            proj = getattr(attn, attr, None)
            if (
                type(proj) is not nn.Linear
                or _has_forward_hooks(proj)
                or not proj.weight.is_cuda
                or proj.weight.device != device
                or proj.weight.dtype != torch.bfloat16
                or not proj.weight.is_contiguous()
            ):
                return False
            if proj.bias is not None and (
                not proj.bias.is_cuda
                or proj.bias.dtype != torch.bfloat16
                or not proj.bias.is_contiguous()
            ):
                return False
        if attn.o_proj.bias is not None:
            return False
        for attr in ("gate_up_proj", "down_proj"):
            proj = getattr(mlp, attr, None)
            if (
                type(proj) is not nn.Linear
                or _has_forward_hooks(proj)
                or proj.bias is not None
                or not proj.weight.is_cuda
                or proj.weight.device != device
                or proj.weight.dtype != torch.bfloat16
                or not proj.weight.is_contiguous()
            ):
                return False
        for norm_attr in (
            "input_layernorm",
            "post_self_attn_layernorm",
            "post_attention_layernorm",
            "post_mlp_layernorm",
        ):
            norm = getattr(lyr, norm_attr, None)
            w = getattr(norm, "weight", None)
            if (
                norm is None
                or _has_forward_hooks(norm)
                or not isinstance(w, torch.Tensor)
                or not w.is_cuda
                or w.device != device
                or w.dtype != torch.bfloat16
                or not w.is_contiguous()
            ):
                return False

    return _get_cuda_ext(device) is not None


def _extract_layer_kv(
    past_key_values: Any, layer_idx: int
) -> tuple[torch.Tensor, torch.Tensor]:
    if hasattr(past_key_values, "layers"):
        layer_cache = past_key_values.layers[layer_idx]
        return layer_cache.keys, layer_cache.values
    return past_key_values[layer_idx]


def _weight_signature(model: nn.Module) -> tuple[Any, ...]:
    lm = model.model.language_model
    ptrs = [
        lm.embed_tokens.weight.data_ptr(),
        lm.norm.weight.data_ptr(),
        model.lm_head.weight.data_ptr(),
    ]
    for lyr in lm.layers:
        attn = lyr.self_attn
        mlp = lyr.mlp
        ptrs.extend(
            (
                attn.q_proj.weight.data_ptr(),
                attn.k_proj.weight.data_ptr(),
                attn.v_proj.weight.data_ptr(),
                attn.o_proj.weight.data_ptr(),
                mlp.gate_up_proj.weight.data_ptr(),
                mlp.down_proj.weight.data_ptr(),
                lyr.input_layernorm.weight.data_ptr(),
                lyr.post_self_attn_layernorm.weight.data_ptr(),
                lyr.post_attention_layernorm.weight.data_ptr(),
                lyr.post_mlp_layernorm.weight.data_ptr(),
            )
        )
    return (lm.embed_tokens.weight.device, tuple(ptrs))


class _GlmImageFastARDecoder:
    """Monolithic CUDA-graphed single-token AR decoder for GLM-Image."""

    def __init__(
        self,
        model: nn.Module,
        ext: Any,
        max_cache_len: int,
        max_steps_cap: int,
    ) -> None:
        self.model = model
        self.ext = ext
        self.lm = model.model.language_model
        self.layers = self.lm.layers
        self.num_layers = len(self.layers)
        cfg = self.lm.config
        self.hidden_size = int(cfg.hidden_size)
        self.num_heads = int(cfg.num_attention_heads)
        self.num_kv_heads = int(cfg.num_key_value_heads)
        self.head_dim = int(
            getattr(cfg, "head_dim", None) or (self.hidden_size // self.num_heads)
        )
        partial = float(cfg.rope_parameters.get("partial_rotary_factor", 1.0))
        self.rot_dim = int(self.head_dim * partial)
        self.inter_dim = int(cfg.intermediate_size)
        self.vocab_size = int(model.lm_head.weight.shape[0])
        self.eps = float(cfg.rms_norm_eps)
        self.device = model.lm_head.weight.device
        self.dtype = torch.bfloat16
        self.max_cache_len = max_cache_len
        self.max_steps_cap = max_steps_cap
        self.weight_sig = _weight_signature(model)

        self._allocate_and_capture()

    def _allocate_and_capture(self) -> None:
        import flashinfer
        import sgl_fa3

        dev = self.device
        dt = self.dtype
        self.k_caches = [
            torch.empty(
                (1, self.max_cache_len, self.num_kv_heads, self.head_dim),
                dtype=dt,
                device=dev,
            )
            for _ in range(self.num_layers)
        ]
        self.v_caches = [
            torch.empty(
                (1, self.max_cache_len, self.num_kv_heads, self.head_dim),
                dtype=dt,
                device=dev,
            )
            for _ in range(self.num_layers)
        ]
        self.buf_cos_table = torch.zeros(
            (self.max_steps_cap, self.rot_dim), dtype=dt, device=dev
        )
        self.buf_sin_table = torch.zeros(
            (self.max_steps_cap, self.rot_dim), dtype=dt, device=dev
        )
        self.buf_output_ids = torch.zeros(
            (self.max_steps_cap + 1,), dtype=torch.long, device=dev
        )

        # Mutable per-step graph state updated on GPU.
        self.buf_token = torch.zeros((1,), dtype=torch.long, device=dev)
        self.buf_step_idx = torch.zeros((1,), dtype=torch.int32, device=dev)
        self.buf_cache_pos = torch.zeros((1,), dtype=torch.int32, device=dev)
        self.buf_seqlens = torch.ones((1,), dtype=torch.int32, device=dev)
        self.buf_seed = torch.zeros((1,), dtype=torch.int64, device=dev)
        self.buf_offset = torch.zeros((1,), dtype=torch.int64, device=dev)
        self.buf_inv_temp = torch.ones((1, 1), dtype=torch.float32, device=dev)
        self.buf_top_p = torch.ones((1,), dtype=torch.float32, device=dev)

        # Scratch activation buffers reused across layers.
        self.buf_res = torch.empty((1, self.hidden_size), dtype=dt, device=dev)
        self.buf_x = torch.empty((1, self.hidden_size), dtype=dt, device=dev)
        self.buf_qkv = torch.empty(
            (1, (self.num_heads + 2 * self.num_kv_heads) * self.head_dim),
            dtype=dt,
            device=dev,
        )
        self.buf_q = torch.empty(
            (1, 1, self.num_heads, self.head_dim), dtype=dt, device=dev
        )
        self.buf_o = torch.empty((1, self.hidden_size), dtype=dt, device=dev)
        self.buf_act = torch.empty((1, self.inter_dim), dtype=dt, device=dev)
        self.buf_mlp = torch.empty((1, self.hidden_size), dtype=dt, device=dev)
        self.buf_logits = torch.empty((1, self.vocab_size), dtype=dt, device=dev)

        ext = self.ext
        lm = self.lm
        layers = self.layers
        num_layers = self.num_layers
        lm_head_w = self.model.lm_head.weight
        H = self.hidden_size
        Hq = self.num_heads
        Hkv = self.num_kv_heads
        D = self.head_dim
        rot_dim = self.rot_dim
        eps = self.eps

        def _decode_step() -> None:
            ext.fused_embed_rmsnorm(
                self.buf_token,
                lm.embed_tokens.weight,
                layers[0].input_layernorm.weight,
                self.buf_res,
                self.buf_x,
                eps,
            )
            for i in range(num_layers):
                lyr = layers[i]
                attn = lyr.self_attn
                ext.bf16_qkv_gemv_out(
                    self.buf_x,
                    attn.q_proj.weight,
                    attn.q_proj.bias,
                    attn.k_proj.weight,
                    attn.k_proj.bias,
                    attn.v_proj.weight,
                    attn.v_proj.bias,
                    self.buf_qkv,
                )
                ext.fused_mrope_kv_write(
                    self.buf_qkv,
                    self.buf_cos_table,
                    self.buf_sin_table,
                    self.buf_step_idx,
                    self.buf_cache_pos,
                    self.buf_q,
                    self.k_caches[i],
                    self.v_caches[i],
                    Hq,
                    Hkv,
                    D,
                    rot_dim,
                )
                attn_out = sgl_fa3.flash_attn_with_kvcache(
                    self.buf_q,
                    self.k_caches[i],
                    self.v_caches[i],
                    cache_seqlens=self.buf_seqlens,
                    causal=True,
                ).view(1, H)
                ext.bf16_gemv_out(attn_out, attn.o_proj.weight, None, self.buf_o)
                ext.fused_post_norm_add_pre_norm(
                    self.buf_o,
                    self.buf_res,
                    lyr.post_self_attn_layernorm.weight,
                    lyr.post_attention_layernorm.weight,
                    self.buf_x,
                    eps,
                )
                ext.bf16_gemv_swiglu_out(
                    self.buf_x, lyr.mlp.gate_up_proj.weight, self.buf_act
                )
                ext.bf16_gemv_out(
                    self.buf_act, lyr.mlp.down_proj.weight, None, self.buf_mlp
                )
                next_norm_w = (
                    layers[i + 1].input_layernorm.weight
                    if i + 1 < num_layers
                    else lm.norm.weight
                )
                ext.fused_post_norm_add_pre_norm(
                    self.buf_mlp,
                    self.buf_res,
                    lyr.post_mlp_layernorm.weight,
                    next_norm_w,
                    self.buf_x,
                    eps,
                )
            ext.bf16_gemv_out(self.buf_x, lm_head_w, None, self.buf_logits)
            probs = F.softmax(self.buf_logits.float() * self.buf_inv_temp, dim=-1)
            sampled = flashinfer.sampling.top_p_sampling_from_probs(
                probs,
                self.buf_top_p,
                deterministic=True,
                seed=self.buf_seed,
                offset=self.buf_offset,
            )
            ext.record_token_and_advance(
                sampled,
                self.buf_token,
                self.buf_output_ids,
                self.buf_step_idx,
                self.buf_cache_pos,
                self.buf_seqlens,
                self.buf_offset,
            )

        # Warm up on a dedicated non-default stream before capturing into CUDAGraph.
        capture_stream = torch.cuda.Stream(device=dev)
        capture_stream.wait_stream(torch.cuda.current_stream(dev))
        with torch.no_grad(), torch.cuda.stream(capture_stream):
            for _ in range(3):
                self.buf_token.zero_()
                self.buf_step_idx.zero_()
                self.buf_cache_pos.fill_(1)
                self.buf_seqlens.fill_(2)
                self.buf_offset.zero_()
                _decode_step()
            capture_stream.synchronize()

            self.graph = torch.cuda.CUDAGraph()
            self.buf_token.zero_()
            self.buf_step_idx.zero_()
            self.buf_cache_pos.fill_(1)
            self.buf_seqlens.fill_(2)
            self.buf_offset.zero_()
            with torch.cuda.graph(self.graph, stream=capture_stream):
                _decode_step()
        torch.cuda.current_stream(dev).wait_stream(capture_stream)

    def ensure_capacity(self, required_cache_len: int, required_steps: int) -> None:
        sig = _weight_signature(self.model)
        if (
            sig == self.weight_sig
            and required_cache_len <= self.max_cache_len
            and required_steps <= self.max_steps_cap
        ):
            return
        self.weight_sig = sig
        if required_cache_len > self.max_cache_len:
            self.max_cache_len = ((required_cache_len + 1023) // 1024) * 1024
        if required_steps > self.max_steps_cap:
            self.max_steps_cap = ((required_steps + 1023) // 1024) * 1024
        self._allocate_and_capture()

    @torch.no_grad()
    def generate(
        self,
        inputs: dict[str, Any],
        max_new_tokens: int,
    ) -> torch.Tensor:
        import flashinfer

        dev = self.device
        gen_cfg = self.model.generation_config
        temperature = float(getattr(gen_cfg, "temperature", 1.0) or 1.0)
        top_p = float(getattr(gen_cfg, "top_p", 1.0) or 1.0)
        eos_cfg = getattr(gen_cfg, "eos_token_id", None)
        if eos_cfg is None:
            eos_ids: list[int] = []
        elif isinstance(eos_cfg, int):
            eos_ids = [eos_cfg]
        else:
            eos_ids = [int(x) for x in eos_cfg]

        # Draw seed deterministically from the active CUDA RNG so torch.manual_seed
        # in GlmImageAR.forward guarantees bit-identical reproducibility per seed.
        sample_seed = torch.randint(
            0, (1 << 62) - 1, (1,), dtype=torch.int64, device=dev
        )

        # 1. Exact HuggingFace prefill (handles T2I and I2I pixel_values/VQVAE/MRoPE).
        prefill_kwargs = dict(inputs)
        prefill_kwargs["use_cache"] = True
        prefill_kwargs["logits_to_keep"] = 1
        prefill_out = self.model(**prefill_kwargs)
        pkv = prefill_out.past_key_values

        k0, _ = _extract_layer_kv(pkv, 0)
        prompt_len = int(k0.shape[2])
        num_decode = max_new_tokens - 1
        self.ensure_capacity(prompt_len + max_new_tokens + 16, max(num_decode, 1))

        for i in range(self.num_layers):
            k_p, v_p = _extract_layer_kv(pkv, i)
            self.k_caches[i][:, :prompt_len].copy_(k_p.transpose(1, 2))
            self.v_caches[i][:, :prompt_len].copy_(v_p.transpose(1, 2))

        self.buf_inv_temp.fill_(1.0 / temperature)
        self.buf_top_p.fill_(top_p)
        self.buf_seed.copy_(sample_seed)
        self.buf_offset.zero_()

        # Sample token 0 from prefill logits.
        logits0 = prefill_out.logits[:, -1, :].float() * self.buf_inv_temp
        probs0 = F.softmax(logits0, dim=-1)
        tok0 = flashinfer.sampling.top_p_sampling_from_probs(
            probs0,
            self.buf_top_p,
            deterministic=True,
            seed=self.buf_seed,
            offset=self.buf_offset,
        ).to(torch.long)

        if num_decode <= 0:
            return tok0.view(1)

        # Precompute all decode MRoPE (cos, sin) tables in one vectorized call.
        cached_pos = getattr(self.model.model, "_cached_decode_position_ids", None)
        if cached_pos is not None and cached_pos.shape[-1] >= num_decode:
            dec_pos = cached_pos[:, :, :num_decode].permute(1, 0, 2)
        else:
            ar = torch.arange(prompt_len, prompt_len + num_decode, device=dev)
            dec_pos = ar.view(1, 1, -1).expand(3, 1, -1)

        cos_t, sin_t = self.lm.rotary_emb(self.buf_x[:, :1], position_ids=dec_pos)
        self.buf_cos_table[:num_decode].copy_(cos_t[0])
        self.buf_sin_table[:num_decode].copy_(sin_t[0])

        self.buf_output_ids[0].copy_(tok0[0])
        self.buf_token.copy_(tok0)
        self.buf_step_idx.zero_()
        self.buf_cache_pos.fill_(prompt_len)
        self.buf_seqlens.fill_(prompt_len + 1)
        self.buf_offset.fill_(1)

        # 2. Monolithic CUDA Graph decode loop (zero per-token host syncs).
        graph = self.graph
        for _ in range(num_decode):
            graph.replay()

        output_ids = self.buf_output_ids[:max_new_tokens].clone()
        if eos_ids:
            if len(eos_ids) == 1:
                eos_mask = output_ids == eos_ids[0]
            else:
                eos_mask = torch.zeros_like(output_ids, dtype=torch.bool)
                for eid in eos_ids:
                    eos_mask |= output_ids == eid
            eos_pos = eos_mask.nonzero(as_tuple=False)
            if eos_pos.numel() > 0:
                output_ids = output_ids[: int(eos_pos[0].item()) + 1]
        return output_ids


def maybe_generate_prior_tokens_fast(
    model: Any,
    inputs: dict[str, Any],
    max_new_tokens: int,
    quality: str = "lossless",
) -> torch.Tensor | None:
    """Run CUDA-graphed fast AR decoding for GLM-Image when eligible, else return None."""
    if not _can_use_fast_ar(model, inputs, max_new_tokens, quality):
        return None

    device = inputs["input_ids"].device
    ext = _get_cuda_ext(device)
    if ext is None:
        return None

    try:
        decoder = _DECODER_CACHE.get(model)
        prompt_len = int(inputs["input_ids"].shape[-1])
        req_cache = max(4096, ((prompt_len + max_new_tokens + 1023) // 1024) * 1024)
        req_steps = max(2048, ((max_new_tokens + 1023) // 1024) * 1024)
        if decoder is None:
            decoder = _GlmImageFastARDecoder(
                model=model,
                ext=ext,
                max_cache_len=req_cache,
                max_steps_cap=req_steps,
            )
            _DECODER_CACHE[model] = decoder
        return decoder.generate(inputs=inputs, max_new_tokens=max_new_tokens)
    except Exception as exc:
        logger.warning(
            "GLM-Image fast CUDA-graphed AR decoder failed; falling back to eager generate: %s",
            exc,
        )
        _DECODER_CACHE.pop(model, None)
        return None
