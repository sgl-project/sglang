# SPDX-License-Identifier: Apache-2.0
import json
import os
from typing import TYPE_CHECKING

import requests
import torch
import torch.nn.functional as F
from torch import nn

from sglang.kernels.ops.activation.activation import silu_and_mul
from sglang.multimodal_gen.runtime.distributed import get_local_torch_device
from sglang.multimodal_gen.runtime.loader.component_loaders.component_loader import (
    ComponentLoader,
)
from sglang.multimodal_gen.runtime.managers.forward_context import set_forward_context
from sglang.multimodal_gen.runtime.managers.memory_managers.layerwise.mixin import (
    LayerwiseOffloadableModuleMixin,
)
from sglang.multimodal_gen.runtime.server_args import ServerArgs
from sglang.multimodal_gen.runtime.utils.logging_utils import init_logger

if TYPE_CHECKING:
    from sglang.multimodal_gen.runtime.models.encoders.mistral_3 import (
        Ministral3ForCausalLM,
    )

logger = init_logger(__name__)

_EOS_CHECK_STRIDE = 8


def _read_model_max_length(model_path: str) -> int | None:
    """Read model_max_length from tokenizer_config.json in the given directory."""
    config_path = os.path.join(model_path, "tokenizer_config.json")
    if os.path.exists(config_path):
        try:
            with open(config_path, encoding="utf-8") as f:
                config = json.load(f)
            val = config.get("model_max_length")
            if val is not None:
                return int(val)
        except Exception as e:
            logger.warning(
                "Failed to read tokenizer_config.json from %s: %s", model_path, e
            )
    return None


def _normalize_device(device: torch.device) -> torch.device:
    if device.type == "cuda":
        idx = device.index if device.index is not None else torch.cuda.current_device()
        return torch.device("cuda", idx)
    return device


def _can_use_ministral3_cuda_graph(model: nn.Module, device: torch.device) -> bool:
    from sglang.multimodal_gen.runtime.models.encoders.mistral_3 import (
        Ministral3ForCausalLM,
    )

    if (
        not isinstance(model, Ministral3ForCausalLM)
        or torch.version.hip is not None
        or device.type != "cuda"
        or not torch.cuda.is_available()
        or torch.cuda.get_device_capability(device)[0] != 9
    ):
        return False
    resolved_dev = torch.device(
        "cuda",
        device.index if device.index is not None else torch.cuda.current_device(),
    )
    cfg = model.config
    if getattr(cfg, "sliding_window", None) is not None:
        return False
    if model.dtype is not torch.bfloat16:
        return False
    if getattr(cfg, "hidden_act", "silu") != "silu":
        return False
    try:
        import sgl_fa3  # noqa: F401
        import sgl_kernel  # noqa: F401
    except Exception:
        return False
    for layer in model.model.layers:
        sa = layer.self_attn
        mlp = layer.mlp
        if sa.use_tensor_parallel:
            return False
        for lin in (
            sa.q_proj,
            sa.k_proj,
            sa.v_proj,
            sa.o_proj,
            mlp.gate_proj,
            mlp.up_proj,
            mlp.down_proj,
        ):
            if type(lin) is not nn.Linear or lin.bias is not None:
                return False
            if (
                lin.weight.device != resolved_dev
                or lin.weight.dtype is not torch.bfloat16
            ):
                return False
    return True


def _sample_next_token(
    logits: torch.Tensor,
    *,
    do_sample: bool,
    temperature: float | None,
    top_p: float | None,
) -> torch.Tensor:
    """Sample next token ``[1, 1]`` from ``logits [1, V]`` on GPU."""
    if not do_sample or (temperature is not None and temperature == 0.0):
        return logits.argmax(dim=-1, keepdim=True)
    scores = logits.float()
    if temperature is not None and temperature != 1.0:
        scores = scores / temperature
    if top_p is not None and 0.0 < top_p < 1.0:
        sorted_logits, sorted_indices = torch.sort(scores, descending=True, dim=-1)
        probs_sorted = torch.softmax(sorted_logits, dim=-1)
        cumulative_probs = torch.cumsum(probs_sorted, dim=-1)
        # Keep the first token above top_p (matches HF TopPLogitsWarper).
        remove_mask = (cumulative_probs - probs_sorted) > top_p
        remove_mask[..., 0] = False
        sorted_logits = sorted_logits.masked_fill(remove_mask, float("-inf"))
        probs = torch.softmax(sorted_logits, dim=-1)
        sampled_sorted = torch.multinomial(probs, num_samples=1)
        return sorted_indices.gather(-1, sampled_sorted)
    probs = torch.softmax(scores, dim=-1)
    return torch.multinomial(probs, num_samples=1)


class _Ministral3CUDAGraphDecoder:
    """Static KV-cache + SM90 FA3 + 1-token CUDA Graph decoder for Ministral-3 PE."""

    def __init__(
        self,
        model: "Ministral3ForCausalLM",
        device: torch.device,
        max_cache_len: int,
    ):
        import sgl_fa3
        import sgl_kernel

        self._sgl_fa3 = sgl_fa3
        self._sgl_kernel = sgl_kernel
        self.model = model
        self.device = _normalize_device(device)
        self.max_cache_len = max_cache_len

        cfg = model.config
        self.num_layers = cfg.num_hidden_layers
        self.num_heads = cfg.num_attention_heads
        self.num_kv_heads = cfg.num_key_value_heads
        self.head_dim = cfg.head_dim
        self.eps = cfg.rms_norm_eps
        self.q_dim = self.num_heads * self.head_dim
        self.kv_dim = self.num_kv_heads * self.head_dim
        self.inter_dim = cfg.intermediate_size

        # Merge QKV and GateUp weights in-place via zero-copy parameter views
        # so prefill continues to work through model(...) with zero extra VRAM.
        self.qkv_weights: list[torch.Tensor] = []
        self.gu_weights: list[torch.Tensor] = []
        for layer in model.model.layers:
            sa = layer.self_attn
            qkv_w = torch.cat(
                (sa.q_proj.weight.data, sa.k_proj.weight.data, sa.v_proj.weight.data),
                dim=0,
            ).contiguous()
            sa.q_proj.weight = nn.Parameter(qkv_w[: self.q_dim], requires_grad=False)
            sa.k_proj.weight = nn.Parameter(
                qkv_w[self.q_dim : self.q_dim + self.kv_dim], requires_grad=False
            )
            sa.v_proj.weight = nn.Parameter(
                qkv_w[self.q_dim + self.kv_dim :], requires_grad=False
            )
            self.qkv_weights.append(qkv_w)

            mlp = layer.mlp
            gu_w = torch.cat(
                (mlp.gate_proj.weight.data, mlp.up_proj.weight.data), dim=0
            ).contiguous()
            mlp.gate_proj.weight = nn.Parameter(
                gu_w[: self.inter_dim], requires_grad=False
            )
            mlp.up_proj.weight = nn.Parameter(
                gu_w[self.inter_dim :], requires_grad=False
            )
            self.gu_weights.append(gu_w)

        # Static KV cache in FA3 BSHD layout: [1, max_cache_len, num_kv_heads, head_dim].
        self.k_caches = [
            torch.empty(
                (1, max_cache_len, self.num_kv_heads, self.head_dim),
                dtype=torch.bfloat16,
                device=device,
            )
            for _ in range(self.num_layers)
        ]
        self.v_caches = [
            torch.empty(
                (1, max_cache_len, self.num_kv_heads, self.head_dim),
                dtype=torch.bfloat16,
                device=device,
            )
            for _ in range(self.num_layers)
        ]

        # Precompute RoPE cos/sin table and optional Llama-4 query scale table.
        all_pos = torch.arange(max_cache_len, device=device, dtype=torch.long)
        dummy_x = torch.empty(
            (1, max_cache_len, self.head_dim), dtype=torch.bfloat16, device=device
        )
        cos_tbl, sin_tbl = model.model.rotary_emb(dummy_x, all_pos.unsqueeze(0))
        self.cos_tbl = cos_tbl[0].contiguous()
        self.sin_tbl = sin_tbl[0].contiguous()

        rope_params = getattr(cfg, "rope_parameters", {}) or {}
        beta = rope_params.get("llama_4_scaling_beta")
        orig_max = rope_params.get("original_max_position_embeddings")
        if beta and orig_max and max_cache_len > orig_max:
            pos_f = all_pos.float()
            q_scale = 1.0 + float(beta) * torch.log(
                torch.floor(pos_f / float(orig_max)) + 1.0
            )
            self.q_scale_tbl: torch.Tensor | None = q_scale.to(
                torch.bfloat16
            ).contiguous()
        else:
            self.q_scale_tbl = None

        self.static_tok = torch.zeros((1, 1), dtype=torch.long, device=device)
        self.static_pos = torch.zeros((1,), dtype=torch.long, device=device)
        self.static_seqlens = torch.zeros((1,), dtype=torch.int32, device=device)
        self.out_buf = torch.empty((max_cache_len,), dtype=torch.long, device=device)

        self.graph: torch.cuda.CUDAGraph | None = None
        self.static_logits: torch.Tensor | None = None
        self._capture_graph()

    def _decode_step_eager(self) -> torch.Tensor:
        sgl_fa3 = self._sgl_fa3
        sgl_kernel = self._sgl_kernel
        layers = self.model.model.layers
        hd = self.head_dim
        half = hd // 2

        h = self.model.model.embed_tokens(self.static_tok).view(1, -1)
        cos = self.cos_tbl.index_select(0, self.static_pos).view(1, 1, 1, hd)
        sin = self.sin_tbl.index_select(0, self.static_pos).view(1, 1, 1, hd)
        q_scale = (
            self.q_scale_tbl.index_select(0, self.static_pos).view(1, 1, 1, 1)
            if self.q_scale_tbl is not None
            else None
        )

        res = h
        h_n = sgl_kernel.rmsnorm(h, layers[0].input_layernorm.weight, self.eps)
        for i, layer in enumerate(layers):
            sa = layer.self_attn
            qkv = F.linear(h_n, self.qkv_weights[i])
            q = qkv[:, : self.q_dim].view(1, 1, self.num_heads, hd)
            k = qkv[:, self.q_dim : self.q_dim + self.kv_dim].view(
                1, 1, self.num_kv_heads, hd
            )
            v = qkv[:, self.q_dim + self.kv_dim :].view(1, 1, self.num_kv_heads, hd)

            q_rot = torch.cat((-q[..., half:], q[..., :half]), dim=-1)
            k_rot = torch.cat((-k[..., half:], k[..., :half]), dim=-1)
            q = q * cos + q_rot * sin
            k = k * cos + k_rot * sin
            if q_scale is not None:
                q = q * q_scale

            self.k_caches[i].index_copy_(1, self.static_pos, k)
            self.v_caches[i].index_copy_(1, self.static_pos, v)
            attn_out = sgl_fa3.flash_attn_with_kvcache(
                q,
                self.k_caches[i],
                self.v_caches[i],
                cache_seqlens=self.static_seqlens,
                softmax_scale=sa.scaling,
                causal=True,
            ).view(1, -1)

            o_out = sa.o_proj(attn_out)
            sgl_kernel.fused_add_rmsnorm(
                o_out, res, layer.post_attention_layernorm.weight, self.eps
            )
            m_out = layer.mlp.down_proj(
                silu_and_mul(F.linear(o_out, self.gu_weights[i]))
            )
            next_w = (
                layers[i + 1].input_layernorm.weight
                if i + 1 < self.num_layers
                else self.model.model.norm.weight
            )
            sgl_kernel.fused_add_rmsnorm(m_out, res, next_w, self.eps)
            h_n = m_out

        return self.model.lm_head(h_n)

    def _capture_graph(self) -> None:
        self.static_pos.fill_(0)
        self.static_seqlens.fill_(1)
        for _ in range(3):
            _ = self._decode_step_eager()
        torch.cuda.synchronize(self.device)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            self.static_logits = self._decode_step_eager()
        torch.cuda.synchronize(self.device)
        self.graph = graph

    def generate(
        self,
        input_ids: torch.Tensor,
        *,
        max_new_tokens: int,
        do_sample: bool = True,
        temperature: float | None = None,
        top_p: float | None = None,
        eos_token_ids: set[int] | None = None,
    ) -> list[int]:
        p_len = int(input_ids.shape[1])
        if max_new_tokens <= 0:
            return []
        max_steps = min(max_new_tokens, self.max_cache_len - p_len)
        if max_steps <= 0:
            return []

        out_p = self.model(input_ids=input_ids, use_cache=True)
        pkv = out_p.past_key_values
        for i in range(self.num_layers):
            k_i = pkv.layers[i].keys  # [1, Hkv, S, D]
            v_i = pkv.layers[i].values
            self.k_caches[i][:, :p_len].copy_(k_i.transpose(1, 2))
            self.v_caches[i][:, :p_len].copy_(v_i.transpose(1, 2))

        next_tok = _sample_next_token(
            out_p.logits[:, -1, :],
            do_sample=do_sample,
            temperature=temperature,
            top_p=top_p,
        )
        self.out_buf[0].copy_(next_tok[0, 0])
        if max_steps == 1:
            return [int(self.out_buf[0].item())]

        eos_set = eos_token_ids or set()
        if eos_set and int(self.out_buf[0].item()) in eos_set:
            return [int(self.out_buf[0].item())]

        self.static_pos.fill_(p_len)
        self.static_seqlens.fill_(p_len + 1)

        produced = 1
        last_checked = 1
        for step in range(1, max_steps):
            self.static_tok.copy_(next_tok)
            self.graph.replay()
            next_tok = _sample_next_token(
                self.static_logits,
                do_sample=do_sample,
                temperature=temperature,
                top_p=top_p,
            )
            self.out_buf[step].copy_(next_tok[0, 0])
            self.static_pos.add_(1)
            self.static_seqlens.add_(1)
            produced = step + 1
            if eos_set and (produced - last_checked) >= _EOS_CHECK_STRIDE:
                chunk = self.out_buf[last_checked:produced].tolist()
                for offset, tid in enumerate(chunk):
                    if tid in eos_set:
                        return self.out_buf[: last_checked + offset + 1].tolist()
                last_checked = produced

        toks = self.out_buf[:produced].tolist()
        if eos_set:
            for idx in range(last_checked, len(toks)):
                if toks[idx] in eos_set:
                    return toks[: idx + 1]
        return toks


class PEModelWrapper(nn.Module, LayerwiseOffloadableModuleMixin):
    layerwise_offload_dit_group_enabled = False
    layer_names = ["model.model.layers"]

    def __init__(self, model, tokenizer, device, model_max_length: int):
        super().__init__()
        self.model = model
        self.pe_tokenizer = tokenizer
        self.device = _normalize_device(device)
        self.model_max_length = model_max_length
        self._cg_decoder: _Ministral3CUDAGraphDecoder | None = None
        self._cg_disabled: bool = False

    def _get_or_init_cg_decoder(
        self, required_len: int
    ) -> _Ministral3CUDAGraphDecoder | None:
        if self._cg_disabled or self.layerwise_offload_managers:
            return None
        if self._cg_decoder is not None:
            if (
                self._cg_decoder.device == self.device
                and required_len <= self._cg_decoder.max_cache_len
            ):
                return self._cg_decoder
            return None
        if not _can_use_ministral3_cuda_graph(self.model, self.device):
            self._cg_disabled = True
            return None
        max_cache_len = max(self.model_max_length * 2, required_len)
        # Cap static cache to keep memory bounded (~270-430 MB for 26 layers).
        if max_cache_len > 4096:
            return None
        try:
            self._cg_decoder = _Ministral3CUDAGraphDecoder(
                self.model, self.device, max_cache_len=max_cache_len
            )
            logger.info(
                "PE model: enabled SM90 FA3 + CUDA Graph decode (max_cache_len=%d).",
                max_cache_len,
            )
        except Exception as exc:
            logger.warning(
                "PE model: CUDA Graph decode unavailable (%s); falling back to eager generate.",
                exc,
            )
            self._cg_disabled = True
            return None
        return self._cg_decoder

    def _eos_token_ids(self) -> set[int]:
        eos = getattr(self.model.generation_config, "eos_token_id", None)
        if eos is None:
            eos = getattr(self.pe_tokenizer, "eos_token_id", None)
        if eos is None:
            return set()
        if isinstance(eos, (list, tuple, set)):
            return {int(x) for x in eos}
        return {int(eos)}

    def generate(self, prompt: str, sampling_params: dict) -> dict:
        inputs = self.pe_tokenizer(
            prompt,
            return_tensors="pt",
            truncation=True,
            max_length=self.model_max_length,
        ).to(self.device)

        input_len = inputs["input_ids"].shape[1]
        max_new_tokens = sampling_params.get("max_new_tokens", self.model_max_length)
        do_sample = sampling_params.get("do_sample", True)
        temperature = sampling_params.get("temperature")
        top_p = sampling_params.get("top_p")

        with torch.no_grad():
            with set_forward_context(current_timestep=0, attn_metadata=None):
                decoder = (
                    self._get_or_init_cg_decoder(input_len + max_new_tokens)
                    if inputs["input_ids"].shape[0] == 1
                    else None
                )
                if decoder is not None:
                    new_token_ids = decoder.generate(
                        inputs["input_ids"],
                        max_new_tokens=max_new_tokens,
                        do_sample=do_sample,
                        temperature=temperature,
                        top_p=top_p,
                        eos_token_ids=self._eos_token_ids(),
                    )
                    text = self.pe_tokenizer.decode(
                        new_token_ids, skip_special_tokens=True
                    )
                    return {"text": text}

                generate_kwargs = dict(
                    **inputs,
                    max_new_tokens=max_new_tokens,
                    do_sample=do_sample,
                )
                if temperature is not None:
                    generate_kwargs["temperature"] = temperature
                if top_p is not None:
                    generate_kwargs["top_p"] = top_p
                output_ids = self.model.generate(**generate_kwargs)

        new_tokens = output_ids[0, input_len:]
        text = self.pe_tokenizer.decode(new_tokens, skip_special_tokens=True)
        return {"text": text}

    def to(self, *args, **kwargs):
        """Move underlying model to device."""
        prev_device = self.device
        super().to(*args, **kwargs)
        device = args[0] if args else kwargs.get("device")
        if isinstance(device, (str, torch.device)):
            self.device = _normalize_device(torch.device(device))
        if self.device != prev_device:
            self._cg_decoder = None
            self._cg_disabled = False
        return self


class SGLangPEModelWrapper:
    def __init__(self, model_url):
        self.model_url = model_url.rstrip("/")
        # Tokenizer is initialized separately during pipeline setup
        self.pe_tokenizer = None

    def generate(self, prompt: str, sampling_params: dict) -> dict:
        response = requests.post(
            self.model_url + "/generate",
            json={
                "text": prompt,
                "sampling_params": sampling_params,
            },
        )

        response.raise_for_status()

        return response.json()

    def to(self, *args, **kwargs):
        logger.debug("Ignoring .to() because PE model is served externally")
        return self


class PELoader(ComponentLoader):
    """Loader for prompt-enhancement causal LM (Ministral-3 based)."""

    component_names = ["pe"]
    expected_library = "transformers"

    def load_customized(
        self, component_model_path: str, server_args: ServerArgs, component_name: str
    ):
        if server_args.pe_server_url is not None:
            logger.info(
                f"Using external SGLang server for PE: {server_args.pe_server_url}"
            )
            return SGLangPEModelWrapper(server_args.pe_server_url)

        logger.info("Loading PE model from %s ...", component_model_path)

        pe_tokenizer_dir = os.path.join(
            os.path.dirname(component_model_path), "pe_tokenizer"
        )
        if not os.path.exists(
            os.path.join(component_model_path, "tokenizer_config.json")
        ) and os.path.exists(os.path.join(pe_tokenizer_dir, "tokenizer_config.json")):
            tokenizer_path = pe_tokenizer_dir
            logger.info(
                "PE tokenizer files not found in %s, using %s",
                component_model_path,
                tokenizer_path,
            )
        else:
            tokenizer_path = component_model_path

        model_max_length = _read_model_max_length(tokenizer_path)
        if model_max_length is None:
            raise RuntimeError(
                f"Cannot load PE model: 'model_max_length' not found in "
                f"{os.path.join(tokenizer_path, 'tokenizer_config.json')}. "
                "Please ensure the PE component directory (or its sibling "
                "pe_tokenizer/ directory) contains a valid tokenizer_config.json "
                "with a 'model_max_length' field."
            )
        logger.info(
            "PE model_max_length=%d (from tokenizer_config.json)", model_max_length
        )

        from transformers import AutoTokenizer

        from sglang.multimodal_gen.runtime.models.encoders.mistral_3 import (
            Ministral3ForCausalLM,
        )

        tokenizer = AutoTokenizer.from_pretrained(
            tokenizer_path,
            trust_remote_code=server_args.trust_remote_code,
        )
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token_id = tokenizer.eos_token_id

        model = Ministral3ForCausalLM.from_pretrained(
            component_model_path,
            torch_dtype=torch.bfloat16,
            trust_remote_code=server_args.trust_remote_code,
        )

        device = (
            torch.device("cpu")
            if server_args.should_start_component_on_cpu(component_name)
            else get_local_torch_device()
        )
        model = model.to(device).eval()

        logger.info(
            "PE model loaded on %s: %s",
            device,
            model.__class__.__name__,
        )

        return PEModelWrapper(
            model=model,
            tokenizer=tokenizer,
            device=device,
            model_max_length=model_max_length,
        )
