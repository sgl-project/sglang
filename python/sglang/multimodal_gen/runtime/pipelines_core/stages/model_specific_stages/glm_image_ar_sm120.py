"""Monolithic CUDA-Graphed SM120 autoregressive decoder for GLM-Image AR.

On NVIDIA Blackwell SM120 GPUs (e.g. RTX PRO 6000), HuggingFace
GlmImageForConditionalGeneration.generate() launches ~500 small eager
PyTorch kernels per token across 40 GQA layers (1,281 tokens per 1024x1024
request, ~35.7s eager).  This module runs stock HuggingFace prefill once and
executes the entire 40-layer single-token decode step (fused embed+RMSNorm,
zero-copy 3-pointer 32B streaming QKV GEMV, partial-rotary 3D MRoPE + KV
append, split-KV GQA FlashDecoding, O-proj GEMV, fused post-RMSNorm+residual+
pre-RMSNorm, fused Gate+Up SwiGLU GEMV, down-proj GEMV, scaled FP32 LM-head
GEMV, softmax, FlashInfer GPU-seeded top-p sampling, and device counter
advance) inside a single monolithic CUDA Graph with zero per-token host syncs.
"""

from __future__ import annotations

import logging
import math
import weakref
from typing import Any

import torch

from sglang.kernels.ops.diffusion import (
    FLASH_DECODE_SPLITS,
    can_use_glm_image_ar_sm120,
    glm_image_ar_sm120_ops,
)

logger = logging.getLogger(__name__)

_EXPECTED_NUM_Q_HEADS = 32
_EXPECTED_NUM_KV_HEADS = 2
_EXPECTED_HEAD_DIM = 128
_EXPECTED_ROTARY_DIM = 64
_DEFAULT_CACHE_CHUNK = 2048

_DECODER_CACHE: weakref.WeakKeyDictionary[torch.nn.Module, Sm120GlmImageArDecoder] = (
    weakref.WeakKeyDictionary()
)


def _load_flashinfer_top_p():
    try:
        from flashinfer.sampling import top_p_sampling_from_probs

        return top_p_sampling_from_probs
    except Exception:
        return None


def _extract_kv_layer(
    past_key_values: Any, layer_idx: int
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Extract (key, value) tensors [B, H_kv, S, D_h] from HF Cache objects."""
    layers = getattr(past_key_values, "layers", None)
    if layers is not None and layer_idx < len(layers):
        layer = layers[layer_idx]
        keys = getattr(layer, "keys", None)
        values = getattr(layer, "values", None)
        if isinstance(keys, torch.Tensor) and isinstance(values, torch.Tensor):
            return keys, values
    key_cache = getattr(past_key_values, "key_cache", None)
    value_cache = getattr(past_key_values, "value_cache", None)
    if key_cache is not None and value_cache is not None and layer_idx < len(key_cache):
        return key_cache[layer_idx], value_cache[layer_idx]
    try:
        entry = past_key_values[layer_idx]
        if isinstance(entry, tuple) and len(entry) >= 2:
            return entry[0], entry[1]
    except Exception:
        pass
    return None


def _has_hooks(module: torch.nn.Module) -> bool:
    return bool(
        getattr(module, "_forward_hooks", None)
        or getattr(module, "_forward_pre_hooks", None)
    )


def _is_contiguous_bf16_cuda(tensor: Any, device: torch.device) -> bool:
    return (
        isinstance(tensor, torch.Tensor)
        and tensor.is_cuda
        and tensor.device == device
        and tensor.dtype == torch.bfloat16
        and tensor.is_contiguous()
    )


def _extract_sampling_params(
    model: torch.nn.Module,
) -> tuple[float, float, int | None] | None:
    """Return (temperature, top_p, eos_token_id) if config is supported."""
    gen_cfg = getattr(model, "generation_config", None)
    if gen_cfg is None:
        return None
    if not getattr(gen_cfg, "do_sample", True):
        return None
    if getattr(gen_cfg, "num_beams", 1) not in (None, 1):
        return None
    if getattr(gen_cfg, "repetition_penalty", 1.0) not in (None, 1.0):
        return None
    if getattr(gen_cfg, "min_new_tokens", None) not in (None, 0):
        return None
    if getattr(gen_cfg, "min_length", 0) not in (None, 0):
        return None
    if getattr(gen_cfg, "bad_words_ids", None) is not None:
        return None
    if getattr(gen_cfg, "suppress_tokens", None) is not None:
        return None
    if getattr(gen_cfg, "begin_suppress_tokens", None) is not None:
        return None
    if getattr(gen_cfg, "typical_p", 1.0) not in (None, 1.0):
        return None
    if getattr(gen_cfg, "min_p", None) not in (None, 0.0):
        return None

    temperature = getattr(gen_cfg, "temperature", 1.0)
    top_p = getattr(gen_cfg, "top_p", 1.0)
    top_k = getattr(gen_cfg, "top_k", None)
    if temperature is None:
        temperature = 1.0
    if top_p is None:
        top_p = 1.0
    temperature = float(temperature)
    top_p = float(top_p)
    if temperature <= 0.0 or not (0.0 < top_p <= 1.0):
        return None

    lm_head = getattr(model, "lm_head", None)
    vocab_size = (
        int(lm_head.weight.shape[0])
        if lm_head is not None and hasattr(lm_head, "weight")
        else 0
    )
    if top_k is not None and int(top_k) > 0 and int(top_k) < vocab_size:
        return None

    eos = getattr(gen_cfg, "eos_token_id", None)
    if isinstance(eos, (list, tuple)):
        if len(eos) == 1:
            eos_id = int(eos[0])
        elif len(eos) == 0:
            eos_id = None
        else:
            return None
    elif eos is None:
        eos_id = None
    else:
        eos_id = int(eos)
    return temperature, top_p, eos_id


def _is_model_eligible(
    model: torch.nn.Module,
    inputs: dict[str, Any],
    max_new_tokens: int,
) -> tuple[torch.device, float, float, int | None] | None:
    if not can_use_glm_image_ar_sm120():
        return None
    if model.training:
        return None
    if max_new_tokens < 1:
        return None
    input_ids = inputs.get("input_ids")
    if not isinstance(input_ids, torch.Tensor) or not input_ids.is_cuda:
        return None
    if input_ids.ndim != 2 or input_ids.shape[0] != 1 or input_ids.shape[1] < 1:
        return None

    device = input_ids.device
    if _load_flashinfer_top_p() is None:
        return None

    sampling = _extract_sampling_params(model)
    if sampling is None:
        return None

    base = getattr(model, "model", None)
    lm = getattr(base, "language_model", None)
    lm_head = getattr(model, "lm_head", None)
    if base is None or lm is None or lm_head is None:
        return None
    if _has_hooks(model) or _has_hooks(base) or _has_hooks(lm) or _has_hooks(lm_head):
        return None

    text_cfg = getattr(lm, "config", None)
    if text_cfg is None:
        return None
    hidden_size = int(getattr(text_cfg, "hidden_size", 0))
    num_q_heads = int(getattr(text_cfg, "num_attention_heads", 0))
    num_kv_heads = int(getattr(text_cfg, "num_key_value_heads", 0))
    head_dim = int(
        getattr(text_cfg, "head_dim", None) or (hidden_size // max(num_q_heads, 1))
    )
    if (
        num_q_heads != _EXPECTED_NUM_Q_HEADS
        or num_kv_heads != _EXPECTED_NUM_KV_HEADS
        or head_dim != _EXPECTED_HEAD_DIM
        or hidden_size != num_q_heads * head_dim
        or hidden_size % 8 != 0
    ):
        return None
    if getattr(text_cfg, "hidden_act", None) != "silu":
        return None
    rope_params = getattr(text_cfg, "rope_parameters", None) or {}
    partial_rotary = float(
        rope_params.get(
            "partial_rotary_factor",
            getattr(text_cfg, "partial_rotary_factor", 1.0),
        )
    )
    if int(round(head_dim * partial_rotary)) != _EXPECTED_ROTARY_DIM:
        return None

    embed = getattr(lm, "embed_tokens", None)
    final_norm = getattr(lm, "norm", None)
    layers = getattr(lm, "layers", None)
    rotary_emb = getattr(lm, "rotary_emb", None)
    if (
        embed is None
        or final_norm is None
        or layers is None
        or rotary_emb is None
        or len(layers) == 0
    ):
        return None
    if not _is_contiguous_bf16_cuda(embed.weight, device):
        return None
    if not _is_contiguous_bf16_cuda(final_norm.weight, device):
        return None
    if not _is_contiguous_bf16_cuda(lm_head.weight, device) or lm_head.bias is not None:
        return None

    for layer in layers:
        if _has_hooks(layer):
            return None
        attn = getattr(layer, "self_attn", None)
        mlp = getattr(layer, "mlp", None)
        if attn is None or mlp is None or _has_hooks(attn) or _has_hooks(mlp):
            return None
        for attr in (
            "input_layernorm",
            "post_self_attn_layernorm",
            "post_attention_layernorm",
            "post_mlp_layernorm",
        ):
            mod = getattr(layer, attr, None)
            if mod is None or not _is_contiguous_bf16_cuda(mod.weight, device):
                return None
        for proj in (attn.q_proj, attn.k_proj, attn.v_proj, attn.o_proj):
            if not _is_contiguous_bf16_cuda(proj.weight, device):
                return None
        if attn.o_proj.bias is not None:
            return None
        q_has_b = attn.q_proj.bias is not None
        if (attn.k_proj.bias is not None) != q_has_b or (
            attn.v_proj.bias is not None
        ) != q_has_b:
            return None
        if q_has_b and not all(
            _is_contiguous_bf16_cuda(p.bias, device)
            for p in (attn.q_proj, attn.k_proj, attn.v_proj)
        ):
            return None
        if (
            not _is_contiguous_bf16_cuda(mlp.gate_up_proj.weight, device)
            or mlp.gate_up_proj.bias is not None
            or not _is_contiguous_bf16_cuda(mlp.down_proj.weight, device)
            or mlp.down_proj.bias is not None
        ):
            return None
        if mlp.gate_up_proj.weight.shape[0] != 2 * mlp.down_proj.weight.shape[1]:
            return None
        if mlp.down_proj.weight.shape[1] % 8 != 0:
            return None

    return device, sampling[0], sampling[1], sampling[2]


class Sm120GlmImageArDecoder:
    """Stateful monolithic CUDA-Graphed SM120 AR decoder for one GLM-Image VLM."""

    def __init__(self, model: torch.nn.Module, device: torch.device) -> None:
        self._device = device
        self._ops = glm_image_ar_sm120_ops()
        self._top_p_fn = _load_flashinfer_top_p()
        self._graph: torch.cuda.CUDAGraph | None = None
        self._weight_sig: tuple[int, ...] | None = None
        self._captured_temp: float | None = None
        self._captured_top_p: float | None = None
        self._max_cache_len = 0
        self._max_decode_steps = 0

        lm = model.model.language_model
        text_cfg = lm.config
        self._num_layers = len(lm.layers)
        self._hidden_size = int(text_cfg.hidden_size)
        self._intermediate_size = int(lm.layers[0].mlp.down_proj.weight.shape[1])
        self._vocab_size = int(model.lm_head.weight.shape[0])
        self._eps = float(getattr(text_cfg, "rms_norm_eps", 1e-5))
        self._sm_scale = 1.0 / math.sqrt(float(_EXPECTED_HEAD_DIM))

        # Static per-step scratch buffers (BF16 / FP32)
        self._res_buf = torch.empty(
            self._hidden_size, device=device, dtype=torch.bfloat16
        )
        self._norm_buf = torch.empty(
            self._hidden_size, device=device, dtype=torch.bfloat16
        )
        self._q_buf = torch.empty(
            (_EXPECTED_NUM_Q_HEADS, _EXPECTED_HEAD_DIM),
            device=device,
            dtype=torch.bfloat16,
        )
        self._k_buf = torch.empty(
            (_EXPECTED_NUM_KV_HEADS, _EXPECTED_HEAD_DIM),
            device=device,
            dtype=torch.bfloat16,
        )
        self._v_buf = torch.empty(
            (_EXPECTED_NUM_KV_HEADS, _EXPECTED_HEAD_DIM),
            device=device,
            dtype=torch.bfloat16,
        )
        self._attn_out = torch.empty(
            (_EXPECTED_NUM_Q_HEADS, _EXPECTED_HEAD_DIM),
            device=device,
            dtype=torch.bfloat16,
        )
        self._proj_buf = torch.empty(
            self._hidden_size, device=device, dtype=torch.bfloat16
        )
        self._mlp_buf = torch.empty(
            self._intermediate_size, device=device, dtype=torch.bfloat16
        )
        self._logits_fp32 = torch.empty(
            self._vocab_size, device=device, dtype=torch.float32
        )
        self._partial_m = torch.empty(
            (_EXPECTED_NUM_Q_HEADS, FLASH_DECODE_SPLITS),
            device=device,
            dtype=torch.float32,
        )
        self._partial_l = torch.empty(
            (_EXPECTED_NUM_Q_HEADS, FLASH_DECODE_SPLITS),
            device=device,
            dtype=torch.float32,
        )
        self._partial_o = torch.empty(
            (_EXPECTED_NUM_Q_HEADS, FLASH_DECODE_SPLITS, _EXPECTED_HEAD_DIM),
            device=device,
            dtype=torch.float32,
        )
        self._dummy_bias = torch.empty(1, device=device, dtype=torch.bfloat16)

        # Device scalars mutated purely on GPU inside the captured graph
        self._d_cur_token = torch.zeros(1, device=device, dtype=torch.int64)
        self._d_step = torch.zeros(1, device=device, dtype=torch.int32)
        self._d_kv_pos = torch.zeros(1, device=device, dtype=torch.int32)
        self._d_rng_seed = torch.zeros(1, device=device, dtype=torch.int64)
        self._d_rng_offset = torch.zeros(1, device=device, dtype=torch.int64)

        # Dynamically sized static caches (allocated on first use)
        self._k_caches: list[torch.Tensor] = []
        self._v_caches: list[torch.Tensor] = []
        self._cos_table = torch.empty(
            0, _EXPECTED_ROTARY_DIM, device=device, dtype=torch.bfloat16
        )
        self._sin_table = torch.empty(
            0, _EXPECTED_ROTARY_DIM, device=device, dtype=torch.bfloat16
        )
        self._out_tokens = torch.empty(0, device=device, dtype=torch.int64)

    @staticmethod
    def _compute_weight_signature(model: torch.nn.Module) -> tuple[int, ...]:
        lm = model.model.language_model
        ptrs = [
            lm.embed_tokens.weight.data_ptr(),
            lm.norm.weight.data_ptr(),
            model.lm_head.weight.data_ptr(),
        ]
        for layer in lm.layers:
            attn = layer.self_attn
            mlp = layer.mlp
            ptrs.extend(
                (
                    layer.input_layernorm.weight.data_ptr(),
                    layer.post_self_attn_layernorm.weight.data_ptr(),
                    layer.post_attention_layernorm.weight.data_ptr(),
                    layer.post_mlp_layernorm.weight.data_ptr(),
                    attn.q_proj.weight.data_ptr(),
                    attn.k_proj.weight.data_ptr(),
                    attn.v_proj.weight.data_ptr(),
                    attn.o_proj.weight.data_ptr(),
                    attn.q_proj.bias.data_ptr() if attn.q_proj.bias is not None else 0,
                    attn.k_proj.bias.data_ptr() if attn.k_proj.bias is not None else 0,
                    attn.v_proj.bias.data_ptr() if attn.v_proj.bias is not None else 0,
                    mlp.gate_up_proj.weight.data_ptr(),
                    mlp.down_proj.weight.data_ptr(),
                )
            )
        return tuple(ptrs)

    def _ensure_capacity(self, needed_cache: int, needed_steps: int) -> bool:
        grown = False
        if needed_cache > self._max_cache_len:
            new_cache = (
                (needed_cache + _DEFAULT_CACHE_CHUNK - 1) // _DEFAULT_CACHE_CHUNK
            ) * _DEFAULT_CACHE_CHUNK
            self._k_caches = [
                torch.empty(
                    (new_cache, _EXPECTED_NUM_KV_HEADS, _EXPECTED_HEAD_DIM),
                    device=self._device,
                    dtype=torch.bfloat16,
                )
                for _ in range(self._num_layers)
            ]
            self._v_caches = [
                torch.empty(
                    (new_cache, _EXPECTED_NUM_KV_HEADS, _EXPECTED_HEAD_DIM),
                    device=self._device,
                    dtype=torch.bfloat16,
                )
                for _ in range(self._num_layers)
            ]
            self._max_cache_len = new_cache
            grown = True

        if needed_steps > self._max_decode_steps:
            new_steps = (
                (needed_steps + _DEFAULT_CACHE_CHUNK - 1) // _DEFAULT_CACHE_CHUNK
            ) * _DEFAULT_CACHE_CHUNK
            self._cos_table = torch.empty(
                (new_steps, _EXPECTED_ROTARY_DIM),
                device=self._device,
                dtype=torch.bfloat16,
            )
            self._sin_table = torch.empty(
                (new_steps, _EXPECTED_ROTARY_DIM),
                device=self._device,
                dtype=torch.bfloat16,
            )
            self._out_tokens = torch.empty(
                new_steps, device=self._device, dtype=torch.int64
            )
            self._max_decode_steps = new_steps
            grown = True
        return grown

    def _run_one_step_ops(
        self,
        model: torch.nn.Module,
        inv_temp: float,
        top_p: float,
        *,
        sample_and_advance: bool = True,
    ) -> None:
        ops = self._ops
        lm = model.model.language_model
        layers = lm.layers
        final_norm_w = lm.norm.weight
        dummy_b = self._dummy_bias

        ops.embed_rmsnorm(
            self._res_buf,
            self._norm_buf,
            lm.embed_tokens.weight,
            layers[0].input_layernorm.weight,
            self._d_cur_token,
            self._eps,
        )

        num_layers = self._num_layers
        for i in range(num_layers):
            layer = layers[i]
            attn = layer.self_attn
            mlp = layer.mlp
            has_bias = attn.q_proj.bias is not None
            b_q = attn.q_proj.bias if has_bias else dummy_b
            b_k = attn.k_proj.bias if has_bias else dummy_b
            b_v = attn.v_proj.bias if has_bias else dummy_b

            ops.qkv_gemv(
                self._q_buf.view(-1),
                self._k_buf.view(-1),
                self._v_buf.view(-1),
                self._norm_buf,
                attn.q_proj.weight,
                attn.k_proj.weight,
                attn.v_proj.weight,
                b_q,
                b_k,
                b_v,
                has_bias,
            )
            ops.mrope_kv_append(
                self._q_buf,
                self._k_buf,
                self._v_buf,
                self._k_caches[i],
                self._v_caches[i],
                self._cos_table,
                self._sin_table,
                self._d_step,
                self._d_kv_pos,
            )
            ops.gqa_flash_decode(
                self._attn_out,
                self._q_buf,
                self._k_caches[i],
                self._v_caches[i],
                self._partial_m,
                self._partial_l,
                self._partial_o,
                self._d_kv_pos,
                self._sm_scale,
            )
            ops.bf16_gemv(self._proj_buf, self._attn_out.view(-1), attn.o_proj.weight)
            ops.post_norm_add_pre_norm(
                self._res_buf,
                self._norm_buf,
                self._proj_buf,
                layer.post_self_attn_layernorm.weight,
                layer.post_attention_layernorm.weight,
                self._eps,
            )
            ops.gate_up_swiglu_gemv(
                self._mlp_buf, self._norm_buf, mlp.gate_up_proj.weight
            )
            ops.bf16_gemv(self._proj_buf, self._mlp_buf, mlp.down_proj.weight)
            next_ln_w = (
                layers[i + 1].input_layernorm.weight
                if i + 1 < num_layers
                else final_norm_w
            )
            ops.post_norm_add_pre_norm(
                self._res_buf,
                self._norm_buf,
                self._proj_buf,
                layer.post_mlp_layernorm.weight,
                next_ln_w,
                self._eps,
            )

        ops.lm_head_gemv_fp32(
            self._logits_fp32, self._norm_buf, model.lm_head.weight, inv_temp
        )
        if sample_and_advance:
            probs = torch.softmax(self._logits_fp32.unsqueeze(0), dim=-1)
            sampled_tok = self._top_p_fn(
                probs,
                top_p,
                deterministic=True,
                seed=self._d_rng_seed,
                offset=self._d_rng_offset,
            )
            ops.record_token_and_advance(
                self._out_tokens,
                self._d_cur_token,
                self._d_step,
                self._d_kv_pos,
                self._d_rng_offset,
                sampled_tok,
            )

    def _ensure_graph(
        self,
        model: torch.nn.Module,
        temperature: float,
        top_p: float,
        needed_cache: int,
        needed_steps: int,
    ) -> None:
        grown = self._ensure_capacity(needed_cache, needed_steps)
        sig = self._compute_weight_signature(model)
        if (
            self._graph is not None
            and not grown
            and sig == self._weight_sig
            and self._captured_temp == temperature
            and self._captured_top_p == top_p
        ):
            return

        inv_temp = 1.0 / temperature
        # Safe dummy state for warmup + graph capture (before real KV seeding).
        self._d_cur_token.zero_()
        self._d_step.zero_()
        self._d_kv_pos.zero_()
        self._d_rng_seed.fill_(1)
        self._d_rng_offset.zero_()
        self._cos_table[:1].fill_(1.0)
        self._sin_table[:1].zero_()

        # Warm up on a dedicated side stream before capture so allocator & JIT are settled.
        capture_stream = torch.cuda.Stream(device=self._device)
        capture_stream.wait_stream(torch.cuda.current_stream(self._device))
        with torch.cuda.stream(capture_stream):
            for _ in range(2):
                self._d_step.zero_()
                self._d_kv_pos.zero_()
                self._run_one_step_ops(model, inv_temp, top_p)
        torch.cuda.current_stream(self._device).wait_stream(capture_stream)
        torch.cuda.synchronize(self._device)

        self._d_step.zero_()
        self._d_kv_pos.zero_()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=capture_stream):
            self._run_one_step_ops(model, inv_temp, top_p)
        torch.cuda.current_stream(self._device).wait_stream(capture_stream)

        self._graph = graph
        self._weight_sig = sig
        self._captured_temp = temperature
        self._captured_top_p = top_p

    def _populate_decode_rope_tables(
        self,
        model: torch.nn.Module,
        prefill_len: int,
        num_decode: int,
    ) -> None:
        base = model.model
        cached = getattr(base, "_cached_decode_position_ids", None)
        cached_prefill = int(getattr(base, "_prefill_len", prefill_len))
        if cached is not None:
            start = max(0, prefill_len - cached_prefill)
            avail = cached[:, :, start : start + num_decode].permute(1, 0, 2)
            if avail.shape[2] < num_decode:
                rem = num_decode - avail.shape[2]
                tail = avail[:, :, -1:].expand(3, 1, rem)
                pos_ids = torch.cat([avail, tail], dim=2).contiguous()
            else:
                pos_ids = avail.contiguous()
        else:
            pos_ids = (
                (
                    torch.arange(num_decode, device=self._device, dtype=torch.long)
                    + prefill_len
                )
                .view(1, 1, -1)
                .repeat(3, 1, 1)
                .contiguous()
            )
        dummy_x = self._norm_buf[:1].view(1, 1, 1)
        cos_all, sin_all = base.language_model.rotary_emb(dummy_x, pos_ids)
        self._cos_table[:num_decode].copy_(cos_all[0])
        self._sin_table[:num_decode].copy_(sin_all[0])

    @torch.no_grad()
    def generate(
        self,
        model: torch.nn.Module,
        inputs: dict[str, Any],
        max_new_tokens: int,
        temperature: float,
        top_p: float,
        eos_token_id: int | None,
    ) -> torch.Tensor:
        # 1. Exact HuggingFace prefill (handles T2I + I2I vision/VQ/3D MRoPE).
        prefill_out = model(**inputs, use_cache=True, logits_to_keep=1)
        prefill_len = int(inputs["input_ids"].shape[-1])

        # 2. Sample token 0 from prefill logits using PyTorch-seeded GPU RNG.
        req_seed = torch.randint(
            0, (1 << 62) - 1, (1,), device=self._device, dtype=torch.int64
        )
        self._d_rng_seed.copy_(req_seed)
        self._d_rng_offset.zero_()

        logits0 = prefill_out.logits[0, -1, :].float() * (1.0 / temperature)
        probs0 = torch.softmax(logits0.unsqueeze(0), dim=-1)
        tok0_i32 = self._top_p_fn(
            probs0,
            top_p,
            deterministic=True,
            seed=self._d_rng_seed,
            offset=self._d_rng_offset,
        )
        tok0_i64 = tok0_i32.to(torch.int64)

        if max_new_tokens == 1:
            return tok0_i64
        if eos_token_id is not None and int(tok0_i64.item()) == eos_token_id:
            return tok0_i64

        num_decode = max_new_tokens - 1
        needed_cache = prefill_len + num_decode

        # 3. Ensure static buffers & monolithic CUDA Graph are captured BEFORE seeding KV.
        self._ensure_graph(
            model,
            temperature=temperature,
            top_p=top_p,
            needed_cache=needed_cache,
            needed_steps=num_decode,
        )

        # 4. Seed static KV caches from HF prefill DynamicCache.
        past_kv = prefill_out.past_key_values
        for i in range(self._num_layers):
            kv = _extract_kv_layer(past_kv, i)
            if kv is None:
                raise RuntimeError(
                    f"Unsupported past_key_values structure for layer {i}: {type(past_kv)}"
                )
            k_pre, v_pre = kv
            # HF layout: [1, H_kv, prefill_len, D_h] -> static [prefill_len, H_kv, D_h]
            self._k_caches[i][:prefill_len].copy_(k_pre[0].transpose(0, 1))
            self._v_caches[i][:prefill_len].copy_(v_pre[0].transpose(0, 1))

        # 5. Precompute exact 3D MRoPE cos/sin table for all decode steps on GPU.
        self._populate_decode_rope_tables(model, prefill_len, num_decode)

        # 6. Initialize GPU decode scalars and replay monolithic graph (zero host syncs!).
        self._d_cur_token.copy_(tok0_i64)
        self._d_step.zero_()
        self._d_kv_pos.fill_(prefill_len)
        self._d_rng_seed.copy_(req_seed)
        self._d_rng_offset.fill_(1)

        graph = self._graph
        assert graph is not None
        for _ in range(num_decode):
            graph.replay()

        # 7. Assemble [tok0, tok1..tok_{N-1}] and truncate after first EOS if present.
        generated = torch.cat([tok0_i64, self._out_tokens[:num_decode]], dim=0)
        if eos_token_id is not None:
            eos_pos = (generated == eos_token_id).nonzero(as_tuple=False)
            if eos_pos.numel() > 0:
                first_eos = int(eos_pos[0].item())
                generated = generated[: first_eos + 1]
        return generated.clone()


def try_generate_glm_image_ar_sm120(
    model: torch.nn.Module,
    inputs: dict[str, Any],
    max_new_tokens: int,
) -> torch.Tensor | None:
    """Run the SM120 monolithic CUDA-Graphed AR decoder if eligible, else None."""
    eligibility = _is_model_eligible(model, inputs, max_new_tokens)
    if eligibility is None:
        return None
    device, temperature, top_p, eos_token_id = eligibility
    decoder = _DECODER_CACHE.get(model)
    if decoder is None or decoder._device != device:
        decoder = Sm120GlmImageArDecoder(model, device)
        _DECODER_CACHE[model] = decoder
    try:
        return decoder.generate(
            model=model,
            inputs=inputs,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
            eos_token_id=eos_token_id,
        )
    except Exception:
        logger.warning(
            "SM120 GLM-Image AR CUDA Graph decode failed; falling back to eager generate",
            exc_info=True,
        )
        return None
