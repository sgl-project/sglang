import math
from typing import List, Optional, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from diffusers.image_processor import VaeImageProcessor
from diffusers.utils.torch_utils import randn_tensor

from sglang.kernels.ops.activation.activation import (
    silu_and_mul_with_activation_rounding,
)
from sglang.multimodal_gen.runtime.distributed import get_local_torch_device
from sglang.multimodal_gen.runtime.managers.forward_context import set_forward_context
from sglang.multimodal_gen.runtime.managers.memory_managers.component_manager import (
    ComponentUse,
)
from sglang.multimodal_gen.runtime.pipelines_core.diffusion_scheduler_utils import (
    retrieve_timesteps,
)
from sglang.multimodal_gen.runtime.pipelines_core.schedule_batch import Req
from sglang.multimodal_gen.runtime.pipelines_core.stages.base import PipelineStage
from sglang.multimodal_gen.runtime.server_args import ServerArgs
from sglang.multimodal_gen.runtime.utils.logging_utils import init_logger
from sglang.multimodal_gen.runtime.utils.precision import align_tensor_to_module_dtype
from sglang.multimodal_gen.runtime.utils.vision import load_image

logger = init_logger(__name__)


def _resolve_text_encoder_dtype(
    text_encoder: object, fallback: torch.dtype = torch.bfloat16
) -> torch.dtype:
    module_dtype = getattr(text_encoder, "dtype", None)
    if isinstance(module_dtype, torch.dtype):
        return module_dtype

    for tensor_source in ("parameters", "buffers"):
        tensors = getattr(text_encoder, tensor_source, None)
        if not callable(tensors):
            continue
        try:
            for tensor in tensors():
                if isinstance(tensor, torch.Tensor) and torch.is_floating_point(tensor):
                    return tensor.dtype
        except TypeError as exc:
            logger.warning(
                "Failed to inspect text encoder %s() for dtype: %s",
                tensor_source,
                exc,
            )

    return fallback


def _seq_lens_from_optional_mask(
    prompt_embeds: torch.Tensor, prompt_embeds_mask: torch.Tensor | None
) -> list[int]:
    """Return real text lengths, treating a missing mask as all tokens valid."""
    if prompt_embeds_mask is None:
        return [int(prompt_embeds.shape[1])] * int(prompt_embeds.shape[0])
    return [int(x) for x in prompt_embeds_mask.sum(dim=1).tolist()]


def _resolve_layered_image_path(image_path: str | list[str]) -> str:
    if isinstance(image_path, str):
        return image_path
    if isinstance(image_path, list) and image_path:
        return image_path[0]
    raise ValueError("Qwen-Image-Layered requires a non-empty image_path.")


# Copied from diffusers.pipelines.qwenimage.pipeline_qwenimage_edit_plus.calculate_dimensions
def calculate_dimensions(target_area, ratio):
    width = math.sqrt(target_area * ratio)
    height = width / ratio

    width = round(width / 32) * 32
    height = round(height / 32) * 32

    return width, height


# Copied from diffusers.pipelines.stable_diffusion.pipeline_stable_diffusion_img2img.retrieve_latents
def retrieve_latents(
    encoder_output: torch.Tensor,
    generator: Optional[torch.Generator] = None,
    sample_mode: str = "sample",
):
    if sample_mode == "sample":
        return encoder_output.sample(generator)
    elif sample_mode == "argmax":
        return encoder_output.mode()
    else:
        return encoder_output


_CAPTION_EOS_CHECK_STRIDE = 8
_CAPTION_MAX_NEW_TOKENS = 512


def _normalize_device(device: torch.device) -> torch.device:
    if device.type == "cuda":
        idx = device.index if device.index is not None else torch.cuda.current_device()
        return torch.device("cuda", idx)
    return device


def _gcfg_get(gcfg, key: str, default):
    if gcfg is None:
        return default
    if isinstance(gcfg, dict):
        return gcfg.get(key, default)
    return getattr(gcfg, key, default)


def _extract_pkv_layer(pkv, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
    if hasattr(pkv, "layers"):
        layer = pkv.layers[idx]
        return layer.keys, layer.values
    if hasattr(pkv, "key_cache"):
        return pkv.key_cache[idx], pkv.value_cache[idx]
    return pkv[idx][0], pkv[idx][1]


def _can_use_qwen25vl_caption_cuda_graph(
    text_encoder: nn.Module, device: torch.device
) -> bool:
    """Strictly Hopper SM90-only (sgl_fa3 ships sm_90a binaries)."""
    if (
        torch.version.hip is not None
        or device.type != "cuda"
        or not torch.cuda.is_available()
        or torch.cuda.get_device_capability(device)[0] != 9
    ):
        return False
    resolved = _normalize_device(device)
    inner = getattr(text_encoder, "model", None)
    lm = getattr(inner, "language_model", None) if inner is not None else None
    lm_head = getattr(text_encoder, "lm_head", None)
    if (
        lm is None
        or lm_head is None
        or not hasattr(lm, "layers")
        or not hasattr(lm, "embed_tokens")
        or not hasattr(lm, "norm")
    ):
        return False
    cfg = getattr(lm, "config", None)
    if cfg is None or getattr(cfg, "hidden_act", "silu") != "silu":
        return False
    if getattr(cfg, "use_sliding_window", False):
        return False
    gcfg = getattr(text_encoder, "generation_config", None)
    if gcfg is not None:
        do_sample = _gcfg_get(gcfg, "do_sample", False)
        top_k = _gcfg_get(gcfg, "top_k", 0)
        num_beams = _gcfg_get(gcfg, "num_beams", 1) or 1
        if num_beams != 1:
            return False
        if do_sample and top_k != 1:
            return False
    try:
        import sgl_fa3  # noqa: F401
        import sgl_kernel  # noqa: F401
    except Exception:
        return False
    if (
        lm_head.weight.device != resolved
        or lm_head.weight.dtype is not torch.bfloat16
        or getattr(lm_head, "bias", None) is not None
    ):
        return False
    for layer in lm.layers:
        sa = layer.self_attn
        mlp = layer.mlp
        if getattr(sa, "use_tensor_parallel", False):
            return False
        if getattr(sa, "sliding_window", None) is not None:
            return False
        if not hasattr(mlp, "gate_proj") or not hasattr(mlp, "up_proj"):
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
            w = getattr(lin, "weight", None)
            if (
                w is None
                or getattr(lin, "quant_config", None) is not None
                or w.device != resolved
                or w.dtype is not torch.bfloat16
            ):
                return False
        if (
            sa.o_proj.bias is not None
            or mlp.down_proj.bias is not None
            or mlp.gate_proj.bias is not None
            or mlp.up_proj.bias is not None
        ):
            return False
    return True


class _Qwen25VLMultimodalCaptionCUDAGraphDecoder:
    """SM90 FA3 1-token CUDA Graph decoder for multimodal Qwen2.5-VL captioning.

    Step-0 multimodal prefill runs through ``text_encoder(...)`` unchanged (preserving
    vision encoding, 3D M-RoPE, and ``rope_deltas`` bit-for-bit), copies prefill KV
    into static FA3 buffers, and runs all subsequent 1-token decode steps via a single
    captured CUDA Graph with zero extra weight VRAM (zero-copy merged views).
    """

    def __init__(
        self,
        text_encoder: nn.Module,
        device: torch.device,
        max_cache_len: int = 4096,
    ):
        import sgl_fa3
        import sgl_kernel

        self._sgl_fa3 = sgl_fa3
        self._sgl_kernel = sgl_kernel
        self.text_encoder = text_encoder
        self.lm = text_encoder.model.language_model
        self.device = _normalize_device(device)
        self.max_cache_len = max_cache_len

        cfg = self.lm.config
        self.num_layers = len(self.lm.layers)
        self.num_heads = int(cfg.num_attention_heads)
        self.num_kv_heads = int(cfg.num_key_value_heads)
        self.head_dim = int(self.lm.layers[0].self_attn.head_dim)
        self.q_dim = self.num_heads * self.head_dim
        self.kv_dim = self.num_kv_heads * self.head_dim
        self.inter_dim = int(cfg.intermediate_size)
        self.vocab_size = int(text_encoder.lm_head.weight.shape[0])
        self.eps = float(getattr(cfg, "rms_norm_eps", 1e-6))

        # Zero-copy merged QKV (weight + bias) and GateUp parameter views.
        self.qkv_weights: list[torch.Tensor] = []
        self.qkv_biases: list[torch.Tensor | None] = []
        self.gu_weights: list[torch.Tensor] = []
        for layer in self.lm.layers:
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

            if (
                sa.q_proj.bias is not None
                and sa.k_proj.bias is not None
                and sa.v_proj.bias is not None
            ):
                qkv_b = torch.cat(
                    (sa.q_proj.bias.data, sa.k_proj.bias.data, sa.v_proj.bias.data),
                    dim=0,
                ).contiguous()
                sa.q_proj.bias = nn.Parameter(qkv_b[: self.q_dim], requires_grad=False)
                sa.k_proj.bias = nn.Parameter(
                    qkv_b[self.q_dim : self.q_dim + self.kv_dim], requires_grad=False
                )
                sa.v_proj.bias = nn.Parameter(
                    qkv_b[self.q_dim + self.kv_dim :], requires_grad=False
                )
                self.qkv_biases.append(qkv_b)
            else:
                self.qkv_biases.append(None)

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

        self.k_caches = [
            torch.empty(
                (1, max_cache_len, self.num_kv_heads, self.head_dim),
                dtype=torch.bfloat16,
                device=self.device,
            )
            for _ in range(self.num_layers)
        ]
        self.v_caches = [
            torch.empty(
                (1, max_cache_len, self.num_kv_heads, self.head_dim),
                dtype=torch.bfloat16,
                device=self.device,
            )
            for _ in range(self.num_layers)
        ]

        rot_emb = self.lm.layers[0].self_attn.rotary_emb
        rope_len = min(max_cache_len + 1024, int(rot_emb.cos_sin_cache.shape[0]))
        cache = rot_emb.cos_sin_cache[:rope_len].to(
            device=self.device, dtype=torch.bfloat16
        )
        half = self.head_dim // 2
        self.cos_tbl = cache[:, :half].contiguous()
        self.sin_tbl = cache[:, half:].contiguous()
        self.max_rope_len = rope_len

        self.static_tok = torch.zeros((1, 1), dtype=torch.long, device=self.device)
        self.static_kv_pos = torch.zeros((1,), dtype=torch.long, device=self.device)
        self.static_rope_pos = torch.zeros((1,), dtype=torch.long, device=self.device)
        self.static_seqlens = torch.zeros((1,), dtype=torch.int32, device=self.device)
        self.static_step = torch.zeros((1,), dtype=torch.long, device=self.device)
        self.static_rep_pen = torch.ones((1,), dtype=torch.float32, device=self.device)
        self.seen_mask = torch.zeros(
            (1, self.vocab_size), dtype=torch.bool, device=self.device
        )
        self.out_buf = torch.empty(
            (max_cache_len,), dtype=torch.long, device=self.device
        )

        self.graph: torch.cuda.CUDAGraph | None = None
        self.static_logits: torch.Tensor | None = None
        self._capture_graph()

    def _decode_step_eager(self) -> torch.Tensor:
        sgl_fa3 = self._sgl_fa3
        sgl_kernel = self._sgl_kernel
        layers = self.lm.layers
        hd = self.head_dim
        half = hd // 2

        h = self.lm.embed_tokens(self.static_tok).view(1, -1)
        cos = self.cos_tbl.index_select(0, self.static_rope_pos).view(1, 1, 1, half)
        sin = self.sin_tbl.index_select(0, self.static_rope_pos).view(1, 1, 1, half)

        res = h
        h_n = sgl_kernel.rmsnorm(h, layers[0].input_layernorm.weight, self.eps)
        for i, layer in enumerate(layers):
            sa = layer.self_attn
            qkv = F.linear(h_n, self.qkv_weights[i], self.qkv_biases[i])
            q = qkv[:, : self.q_dim].view(1, 1, self.num_heads, hd)
            k = qkv[:, self.q_dim : self.q_dim + self.kv_dim].view(
                1, 1, self.num_kv_heads, hd
            )
            v = qkv[:, self.q_dim + self.kv_dim :].view(1, 1, self.num_kv_heads, hd)

            q1, q2 = q[..., :half], q[..., half:]
            k1, k2 = k[..., :half], k[..., half:]
            q = torch.cat((q1 * cos - q2 * sin, q2 * cos + q1 * sin), dim=-1)
            k = torch.cat((k1 * cos - k2 * sin, k2 * cos + k1 * sin), dim=-1)

            self.k_caches[i].index_copy_(1, self.static_kv_pos, k)
            self.v_caches[i].index_copy_(1, self.static_kv_pos, v)
            attn_out = sgl_fa3.flash_attn_with_kvcache(
                q,
                self.k_caches[i],
                self.v_caches[i],
                cache_seqlens=self.static_seqlens,
                softmax_scale=sa.scaling,
                causal=True,
            ).view(1, -1)

            o_out = F.linear(attn_out, sa.o_proj.weight)
            sgl_kernel.fused_add_rmsnorm(
                o_out, res, layer.post_attention_layernorm.weight, self.eps
            )
            m_out = F.linear(
                silu_and_mul_with_activation_rounding(
                    F.linear(o_out, self.gu_weights[i])
                ),
                layer.mlp.down_proj.weight,
            )
            next_w = (
                layers[i + 1].input_layernorm.weight
                if i + 1 < self.num_layers
                else self.lm.norm.weight
            )
            sgl_kernel.fused_add_rmsnorm(m_out, res, next_w, self.eps)
            h_n = m_out

        return self.text_encoder.lm_head(h_n)

    def _decode_and_select_eager(self) -> torch.Tensor:
        logits = self._decode_step_eager()
        scores = logits.float()
        penalized = torch.where(
            scores < 0, scores * self.static_rep_pen, scores / self.static_rep_pen
        )
        scores = torch.where(self.seen_mask, penalized, scores)
        next_tok = scores.argmax(dim=-1, keepdim=True)
        self.seen_mask[0].index_fill_(0, next_tok.view(-1), True)
        self.out_buf.index_copy_(0, self.static_step, next_tok.view(1))
        self.static_tok.copy_(next_tok)
        self.static_kv_pos.add_(1)
        self.static_rope_pos.add_(1)
        self.static_seqlens.add_(1)
        self.static_step.add_(1)
        return logits

    def _capture_graph(self) -> None:
        for _ in range(3):
            self.static_tok.zero_()
            self.static_kv_pos.zero_()
            self.static_rope_pos.zero_()
            self.static_seqlens.fill_(1)
            self.static_step.zero_()
            self.static_rep_pen.fill_(1.0)
            self.seen_mask.zero_()
            _ = self._decode_and_select_eager()
        self.static_tok.zero_()
        self.static_kv_pos.zero_()
        self.static_rope_pos.zero_()
        self.static_seqlens.fill_(1)
        self.static_step.zero_()
        self.static_rep_pen.fill_(1.0)
        self.seen_mask.zero_()
        torch.cuda.synchronize(self.device)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            self.static_logits = self._decode_and_select_eager()
        torch.cuda.synchronize(self.device)
        self.graph = graph

    def _select_first_token(
        self, logits: torch.Tensor, repetition_penalty: float
    ) -> torch.Tensor:
        if repetition_penalty != 1.0:
            scores = logits.float()
            penalized = torch.where(
                scores < 0, scores * repetition_penalty, scores / repetition_penalty
            )
            scores = torch.where(self.seen_mask, penalized, scores)
            return scores.argmax(dim=-1, keepdim=True)
        return logits.argmax(dim=-1, keepdim=True)

    @torch.no_grad()
    def generate(
        self,
        *,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        pixel_values: torch.Tensor | None = None,
        image_grid_thw: torch.Tensor | None = None,
        max_new_tokens: int = _CAPTION_MAX_NEW_TOKENS,
        repetition_penalty: float = 1.0,
        eos_token_ids: set[int] | None = None,
    ) -> list[int] | None:
        p_len = int(input_ids.shape[1])
        max_steps = min(max_new_tokens, self.max_cache_len - p_len)
        if max_steps <= 0:
            return []

        if attention_mask is None:
            attention_mask = torch.ones_like(input_ids)
        self.text_encoder.model.rope_deltas = None
        prefill_out = self.text_encoder(
            input_ids=input_ids,
            attention_mask=attention_mask,
            pixel_values=pixel_values,
            image_grid_thw=image_grid_thw,
            use_cache=True,
            cache_position=torch.arange(p_len, device=self.device),
            logits_to_keep=1,
        )
        rope_deltas = self.text_encoder.model.rope_deltas
        rope_delta = (
            int(rope_deltas.reshape(-1)[0].item()) if rope_deltas is not None else 0
        )
        start_rope_pos = p_len + rope_delta
        if start_rope_pos < 0 or start_rope_pos + max_steps > self.max_rope_len:
            return None

        pkv = prefill_out.past_key_values
        for i in range(self.num_layers):
            k_i, v_i = _extract_pkv_layer(pkv, i)
            self.k_caches[i][:, :p_len].copy_(k_i.transpose(1, 2))
            self.v_caches[i][:, :p_len].copy_(v_i.transpose(1, 2))

        self.seen_mask.zero_()
        self.seen_mask[0].index_fill_(0, input_ids[0], True)

        first_logits = prefill_out.logits[:, -1, :]
        next_tok = self._select_first_token(first_logits, repetition_penalty)
        self.seen_mask[0].index_fill_(0, next_tok.view(-1), True)
        self.out_buf[0].copy_(next_tok[0, 0])

        eos_set = eos_token_ids or set()
        if max_steps == 1 or (eos_set and int(self.out_buf[0].item()) in eos_set):
            return [int(self.out_buf[0].item())]

        self.static_tok.copy_(next_tok)
        self.static_kv_pos.fill_(p_len)
        self.static_rope_pos.fill_(start_rope_pos)
        self.static_seqlens.fill_(p_len + 1)
        self.static_step.fill_(1)
        self.static_rep_pen.fill_(repetition_penalty)

        produced = 1
        last_checked = 1
        for step in range(1, max_steps):
            self.graph.replay()
            produced = step + 1
            if eos_set and (produced - last_checked) >= _CAPTION_EOS_CHECK_STRIDE:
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


class QwenImageLayeredBeforeDenoisingStage(PipelineStage):
    def __init__(
        self,
        vae,
        text_encoder,
        tokenizer,
        processor,
        transformer,
        scheduler,
        vae_dtype: torch.dtype,
        text_encoder_dtype: torch.dtype,
    ) -> None:
        super().__init__()
        self.vae = vae.to(dtype=vae_dtype)
        self.vae_dtype = vae_dtype
        self.text_encoder_dtype = text_encoder_dtype
        self.text_encoder = text_encoder
        self.tokenizer = tokenizer
        self.processor = processor
        self.transformer = transformer
        self.scheduler = scheduler

        self.vae_scale_factor = 2 ** len(self.vae.temperal_downsample)
        self.image_processor = VaeImageProcessor(
            vae_scale_factor=self.vae_scale_factor * 2
        )
        self.vl_processor = processor
        self.latent_channels = self.vae.z_dim
        # (dtype, device) -> latent mean/std, uploaded once
        self.latent_stats = {}
        self._caption_cg_decoder: _Qwen25VLMultimodalCaptionCUDAGraphDecoder | None = (
            None
        )
        self._caption_cg_disabled: bool = False

        self.prompt_template_encode = "<|im_start|>system\nDescribe the image by detailing the color, shape, size, texture, quantity, text, spatial relationships of the objects and background:<|im_end|>\n<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n"
        self.prompt_template_encode_start_idx = 34
        self.image_caption_prompt_cn = """<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\n# 图像标注器\n你是一个专业的图像标注器。请基于输入图像，撰写图注:\n1.
使用自然、描述性的语言撰写图注，不要使用结构化形式或富文本形式。\n2. 通过加入以下内容，丰富图注细节：\n - 对象的属性：如数量、颜色、形状、大小、位置、材质、状态、动作等\n -
对象间的视觉关系：如空间关系、功能关系、动作关系、从属关系、比较关系、因果关系等\n - 环境细节：例如天气、光照、颜色、纹理、气氛等\n - 文字内容：识别图像中清晰可见的文字，不做翻译和解释，用引号在图注中强调\n3.
保持真实性与准确性：\n - 不要使用笼统的描述\n -
描述图像中所有可见的信息，但不要加入没有在图像中出现的内容\n<|vision_start|><|image_pad|><|vision_end|><|im_end|>\n<|im_start|>assistant\n"""
        self.image_caption_prompt_en = """<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\n# Image Annotator\nYou are a professional
image annotator. Please write an image caption based on the input image:\n1. Write the caption using natural,
descriptive language without structured formats or rich text.\n2. Enrich caption details by including: \n - Object
attributes, such as quantity, color, shape, size, material, state, position, actions, and so on\n - Vision Relations
between objects, such as spatial relations, functional relations, possessive relations, attachment relations, action
relations, comparative relations, causal relations, and so on\n - Environmental details, such as weather, lighting,
colors, textures, atmosphere, and so on\n - Identify the text clearly visible in the image, without translation or
explanation, and highlight it in the caption with quotation marks\n3. Maintain authenticity and accuracy:\n - Avoid
generalizations\n - Describe all visible information in the image, while do not add information not explicitly shown in
the image\n<|vision_start|><|image_pad|><|vision_end|><|im_end|>\n<|im_start|>assistant\n"""

    def component_uses(
        self, server_args: ServerArgs, stage_name: str | None = None
    ) -> list[ComponentUse]:
        stage_name = self._component_stage_name(stage_name)
        return [
            ComponentUse(
                stage_name,
                "text_encoder",
                target_dtype=self.text_encoder_dtype,
            ),
            ComponentUse(
                stage_name,
                "vae",
                target_dtype=self.vae_dtype,
            ),
        ]

    # Copied from diffusers.pipelines.qwenimage.pipeline_qwenimage.QwenImagePipeline._extract_masked_hidden
    def _extract_masked_hidden(self, hidden_states: torch.Tensor, mask: torch.Tensor):
        bool_mask = mask.bool()
        valid_lengths = bool_mask.sum(dim=1)
        selected = hidden_states[bool_mask]
        split_result = torch.split(selected, valid_lengths.tolist(), dim=0)

        return split_result

    def _get_or_init_caption_cg_decoder(
        self, device: torch.device, required_len: int
    ) -> _Qwen25VLMultimodalCaptionCUDAGraphDecoder | None:
        if self._caption_cg_disabled or getattr(
            self.text_encoder, "layerwise_offload_managers", None
        ):
            return None
        resolved = _normalize_device(device)
        if self._caption_cg_decoder is not None:
            if (
                self._caption_cg_decoder.text_encoder is self.text_encoder
                and self._caption_cg_decoder.device == resolved
                and required_len <= self._caption_cg_decoder.max_cache_len
            ):
                return self._caption_cg_decoder
            if self._caption_cg_decoder.device != resolved:
                self._caption_cg_decoder = None
            else:
                return None
        if not _can_use_qwen25vl_caption_cuda_graph(self.text_encoder, resolved):
            self._caption_cg_disabled = True
            return None
        max_cache_len = max(4096, required_len)
        if max_cache_len > 8192:
            return None
        try:
            self._caption_cg_decoder = _Qwen25VLMultimodalCaptionCUDAGraphDecoder(
                self.text_encoder, resolved, max_cache_len=max_cache_len
            )
            logger.info(
                "QwenImageLayeredBeforeDenoisingStage: enabled SM90 FA3 multimodal caption CUDA Graph decode (max_cache_len=%d).",
                max_cache_len,
            )
        except Exception as exc:
            logger.warning(
                "QwenImageLayeredBeforeDenoisingStage: CUDA Graph caption decode unavailable (%s); falling back to eager.",
                exc,
            )
            self._caption_cg_disabled = True
            return None
        return self._caption_cg_decoder

    def get_image_caption(self, prompt_image, use_en_prompt=True, device=None):
        if use_en_prompt:
            prompt = self.image_caption_prompt_en
        else:
            prompt = self.image_caption_prompt_cn
        model_inputs = self.vl_processor(
            text=prompt,
            images=prompt_image,
            padding=True,
            return_tensors="pt",
        ).to(device)
        with set_forward_context(current_timestep=0, attn_metadata=None):
            if device is not None and model_inputs["input_ids"].shape[0] == 1:
                decoder = self._get_or_init_caption_cg_decoder(
                    device,
                    int(model_inputs["input_ids"].shape[1]) + _CAPTION_MAX_NEW_TOKENS,
                )
                if decoder is not None:
                    gcfg = getattr(self.text_encoder, "generation_config", None)
                    rep_pen = float(_gcfg_get(gcfg, "repetition_penalty", 1.0) or 1.0)
                    eos_raw = _gcfg_get(gcfg, "eos_token_id", None)
                    if eos_raw is None:
                        eos_raw = getattr(
                            getattr(self.text_encoder, "config", None),
                            "eos_token_id",
                            None,
                        )
                    if eos_raw is None:
                        eos_raw = getattr(self.tokenizer, "eos_token_id", None)
                    if eos_raw is None:
                        eos_set: set[int] = set()
                    elif isinstance(eos_raw, (list, tuple, set)):
                        eos_set = {int(x) for x in eos_raw}
                    else:
                        eos_set = {int(eos_raw)}
                    new_ids = decoder.generate(
                        input_ids=model_inputs["input_ids"],
                        attention_mask=model_inputs.get("attention_mask"),
                        pixel_values=model_inputs.get("pixel_values"),
                        image_grid_thw=model_inputs.get("image_grid_thw"),
                        max_new_tokens=_CAPTION_MAX_NEW_TOKENS,
                        repetition_penalty=rep_pen,
                        eos_token_ids=eos_set,
                    )
                    if new_ids is not None:
                        output_text = self.vl_processor.tokenizer.decode(
                            new_ids,
                            skip_special_tokens=True,
                            clean_up_tokenization_spaces=False,
                        )
                        return output_text.strip()

            generated_ids = self.text_encoder.generate(
                **model_inputs, max_new_tokens=_CAPTION_MAX_NEW_TOKENS
            )
            generated_ids_trimmed = [
                out_ids[len(in_ids) :]
                for in_ids, out_ids in zip(model_inputs.input_ids, generated_ids)
            ]
            output_text = self.vl_processor.batch_decode(
                generated_ids_trimmed,
                skip_special_tokens=True,
                clean_up_tokenization_spaces=False,
            )[0]
            return output_text.strip()

    def _get_qwen_prompt_embeds(
        self,
        prompt: Union[str, List[str]] = None,
        device: Optional[torch.device] = None,
        dtype: Optional[torch.dtype] = None,
    ):
        dtype = dtype or _resolve_text_encoder_dtype(self.text_encoder)

        prompt = [prompt] if isinstance(prompt, str) else prompt

        template = self.prompt_template_encode
        drop_idx = self.prompt_template_encode_start_idx
        txt = [template.format(e) for e in prompt]
        txt_tokens = self.tokenizer(
            txt,
            padding=True,
            return_tensors="pt",
        ).to(device)
        with set_forward_context(current_timestep=0, attn_metadata=None):
            encoder_hidden_states = self.text_encoder(
                input_ids=txt_tokens.input_ids,
                attention_mask=txt_tokens.attention_mask,
                output_hidden_states=True,
            )
        hidden_states = encoder_hidden_states.hidden_states[-1]
        split_hidden_states = self._extract_masked_hidden(
            hidden_states, txt_tokens.attention_mask
        )
        split_hidden_states = [e[drop_idx:] for e in split_hidden_states]
        attn_mask_list = [
            torch.ones(e.size(0), dtype=torch.long, device=e.device)
            for e in split_hidden_states
        ]
        max_seq_len = max([e.size(0) for e in split_hidden_states])
        prompt_embeds = torch.stack(
            [
                torch.cat([u, u.new_zeros(max_seq_len - u.size(0), u.size(1))])
                for u in split_hidden_states
            ]
        )
        encoder_attention_mask = torch.stack(
            [
                torch.cat([u, u.new_zeros(max_seq_len - u.size(0))])
                for u in attn_mask_list
            ]
        )

        prompt_embeds = prompt_embeds.to(dtype=dtype, device=device)

        return prompt_embeds, encoder_attention_mask

    @staticmethod
    def _pack_latents(latents, batch_size, num_channels_latents, height, width, layers):
        latents = latents.view(
            batch_size, layers, num_channels_latents, height // 2, 2, width // 2, 2
        )
        latents = latents.permute(0, 1, 3, 5, 2, 4, 6)
        latents = latents.reshape(
            batch_size, layers * (height // 2) * (width // 2), num_channels_latents * 4
        )

        return latents

    # Copied from diffusers.pipelines.qwenimage.pipeline_qwenimage.QwenImagePipeline.encode_prompt
    def encode_prompt(
        self,
        prompt: Union[str, List[str]],
        device: Optional[torch.device] = None,
        num_images_per_prompt: int = 1,
        prompt_embeds: Optional[torch.Tensor] = None,
        prompt_embeds_mask: Optional[torch.Tensor] = None,
        max_sequence_length: int = 1024,
    ):
        r"""
        Args:
            prompt (`str` or `List[str]`, *optional*):
                prompt to be encoded
            device: (`torch.device`):
                torch device
            num_images_per_prompt (`int`):
                number of images that should be generated per prompt
            prompt_embeds (`torch.Tensor`, *optional*):
                Pre-generated text embeddings. Can be used to easily tweak text inputs, *e.g.* prompt weighting. If not
                provided, text embeddings will be generated from `prompt` input argument.
        """
        prompt = [prompt] if isinstance(prompt, str) else prompt

        if prompt_embeds is None:
            prompt_embeds, prompt_embeds_mask = self._get_qwen_prompt_embeds(
                prompt, device
            )

        prompt_embeds = prompt_embeds[:, :max_sequence_length]
        prompt_embeds_mask = prompt_embeds_mask[:, :max_sequence_length]

        _, seq_len, _ = prompt_embeds.shape
        prompt_embeds = prompt_embeds.repeat(1, num_images_per_prompt, 1)
        prompt_embeds = prompt_embeds.view(num_images_per_prompt, seq_len, -1)
        prompt_embeds_mask = prompt_embeds_mask.repeat(1, num_images_per_prompt, 1)
        prompt_embeds_mask = prompt_embeds_mask.view(num_images_per_prompt, seq_len)

        if prompt_embeds_mask is not None and prompt_embeds_mask.all():
            prompt_embeds_mask = None

        return prompt_embeds, prompt_embeds_mask

    # Copied from diffusers.pipelines.qwenimage.pipeline_qwenimage_edit.QwenImageEditPipeline._encode_vae_image
    def _encode_vae_image(self, image: torch.Tensor, generator: torch.Generator):
        with self.use_declared_component(component_name="vae", module=self.vae) as vae:
            assert vae is not None
            self.vae = vae
            image = align_tensor_to_module_dtype(image, self.vae)
            if isinstance(generator, list):
                image_latents = [
                    retrieve_latents(
                        self.vae.encode(image[i : i + 1]),
                        generator=generator[i],
                        sample_mode="argmax",
                    )
                    for i in range(image.shape[0])
                ]
                image_latents = torch.cat(image_latents, dim=0)
            else:
                image_latents = retrieve_latents(
                    self.vae.encode(image), generator=generator, sample_mode="argmax"
                )
        stats_key = (image_latents.dtype, image_latents.device)
        if stats_key not in self.latent_stats:
            self.latent_stats[stats_key] = tuple(
                torch.tensor(values)
                .view(1, self.latent_channels, 1, 1, 1)
                .to(image_latents.device, image_latents.dtype)
                for values in (
                    self.vae.config.latents_mean,
                    self.vae.config.latents_std,
                )
            )
        latents_mean, latents_std = self.latent_stats[stats_key]
        image_latents = (image_latents - latents_mean) / latents_std
        return image_latents

    def prepare_latents(
        self,
        image,
        batch_size,
        num_channels_latents,
        height,
        width,
        layers,
        dtype,
        device,
        generator,
        latents=None,
    ):
        # VAE applies 8x compression on images but we must also account for packing which requires
        # latent height and width to be divisible by 2.
        height = 2 * (int(height) // (self.vae_scale_factor * 2))
        width = 2 * (int(width) // (self.vae_scale_factor * 2))
        shape = (
            batch_size,
            layers + 1,
            num_channels_latents,
            height,
            width,
        )  ### the generated first image is combined image

        image_latents = None
        if image is not None:
            image = align_tensor_to_module_dtype(image, self.vae, device=device)
            if image.shape[1] != self.latent_channels:
                image_latents = self._encode_vae_image(image=image, generator=generator)
            else:
                image_latents = image
            if (
                batch_size > image_latents.shape[0]
                and batch_size % image_latents.shape[0] == 0
            ):
                # expand init_latents for batch_size
                additional_image_per_prompt = batch_size // image_latents.shape[0]
                image_latents = torch.cat(
                    [image_latents] * additional_image_per_prompt, dim=0
                )
            elif (
                batch_size > image_latents.shape[0]
                and batch_size % image_latents.shape[0] != 0
            ):
                raise ValueError(
                    f"Cannot duplicate `image` of batch size {image_latents.shape[0]} to {batch_size} text prompts."
                )
            else:
                image_latents = torch.cat([image_latents], dim=0)

            image_latent_height, image_latent_width = image_latents.shape[3:]
            image_latents = image_latents.permute(
                0, 2, 1, 3, 4
            )  # (b, c, f, h, w) -> (b, f, c, h, w)
            image_latents = self._pack_latents(
                image_latents,
                batch_size,
                num_channels_latents,
                image_latent_height,
                image_latent_width,
                1,
            )

        if isinstance(generator, list) and len(generator) != batch_size:
            raise ValueError(
                f"You have passed a list of generators of length {len(generator)}, but requested an effective batch"
                f" size of {batch_size}. Make sure the batch size matches the length of the generators."
            )
        if latents is None:
            latents = randn_tensor(
                shape, generator=generator, device=device, dtype=dtype
            )
            latents = self._pack_latents(
                latents, batch_size, num_channels_latents, height, width, layers + 1
            )
        else:
            latents = latents.to(device=device, dtype=dtype)

        return latents, image_latents

    def forward(
        self,
        batch: Req,
        server_args: ServerArgs,
    ) -> Req:
        use_en_prompt = batch.use_en_prompt
        device = get_local_torch_device()
        layers = batch.num_frames
        num_inference_steps = batch.num_inference_steps
        generator = batch.generator

        assert batch.image_path is not None
        # the layered VAE encodes RGBA, so the input's alpha must survive loading
        image = load_image(
            _resolve_layered_image_path(batch.image_path),
            convert_method=lambda image: image.convert("RGBA"),
        )
        image_size = image.size
        resolution = server_args.pipeline_config.resolution
        calculated_width, calculated_height = calculate_dimensions(
            resolution * resolution, image_size[0] / image_size[1]
        )

        height = calculated_height
        width = calculated_width

        multiple_of = self.vae_scale_factor * 2
        width = width // multiple_of * multiple_of
        height = height // multiple_of * multiple_of
        batch.width = width
        batch.height = height

        image = self.image_processor.resize(image, calculated_height, calculated_width)
        prompt_image = image
        image = self.image_processor.preprocess(
            image, calculated_height, calculated_width
        )
        image = image.unsqueeze(2)
        image = align_tensor_to_module_dtype(image, self.vae, device=device)

        prompt = batch.prompt
        with self.use_declared_component(
            component_name="text_encoder",
            module=self.text_encoder,
        ) as text_encoder:
            assert text_encoder is not None
            self.text_encoder = text_encoder
            if not prompt or prompt.isspace():
                prompt = self.get_image_caption(
                    prompt_image, use_en_prompt=use_en_prompt, device=device
                )

            prompt_embeds, prompt_embeds_mask = self.encode_prompt(
                prompt=prompt,
                device=device,
            )

            negative_prompt_embeds, negative_prompt_embeds_mask = self.encode_prompt(
                prompt=batch.negative_prompt,
                device=device,
            )

        num_channels_latents = self.transformer.config.in_channels // 4
        latents, image_latents = self.prepare_latents(
            image,
            1,
            num_channels_latents,
            height,
            width,
            layers,
            prompt_embeds.dtype,
            device,
            generator,
        )
        img_shapes = [
            [
                *[
                    (
                        1,
                        height // self.vae_scale_factor // 2,
                        width // self.vae_scale_factor // 2,
                    )
                    for _ in range(layers + 1)
                ],
                (
                    1,
                    calculated_height // self.vae_scale_factor // 2,
                    calculated_width // self.vae_scale_factor // 2,
                ),
            ]
        ]

        # 5. Prepare timesteps
        scheduler = self.scheduler
        sigmas = np.linspace(1.0, 0, num_inference_steps + 1)[:-1]
        base_seqlen = 256 * 256 / 16 / 16
        mu = (image_latents.shape[1] / base_seqlen) ** 0.5
        timesteps, num_inference_steps = retrieve_timesteps(
            scheduler,
            num_inference_steps,
            device,
            sigmas=sigmas,
            mu=mu,
        )

        txt_seq_lens = _seq_lens_from_optional_mask(prompt_embeds, prompt_embeds_mask)
        negative_txt_seq_lens = _seq_lens_from_optional_mask(
            negative_prompt_embeds, negative_prompt_embeds_mask
        )
        batch.prompt_embeds = [prompt_embeds]
        batch.prompt_embeds_mask = [prompt_embeds_mask]
        batch.prompt_seq_lens = [txt_seq_lens]
        batch.negative_prompt_embeds = [negative_prompt_embeds]
        batch.negative_prompt_embeds_mask = [negative_prompt_embeds_mask]
        batch.negative_prompt_seq_lens = [negative_txt_seq_lens]
        batch.latents = latents
        batch.image_latent = image_latents
        batch.timesteps = timesteps
        batch.scheduler = scheduler
        batch.num_inference_steps = num_inference_steps
        batch.sigmas = None
        batch.generator = torch.manual_seed(0)
        batch.original_condition_image_size = image_size
        batch.raw_latent_shape = latents.shape
        batch.txt_seq_lens = txt_seq_lens
        batch.img_shapes = img_shapes

        return batch
