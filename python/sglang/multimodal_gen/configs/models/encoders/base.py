# Copied and adapted from: https://github.com/hao-ai-lab/FastVideo

# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal

import torch

from sglang.multimodal_gen.configs.models.base import ArchConfig, ModelConfig
from sglang.multimodal_gen.runtime.layers.quantization import QuantizationConfig
from sglang.multimodal_gen.runtime.platforms import AttentionBackendEnum

if TYPE_CHECKING:
    from sglang.srt.layers.quantization.base_config import (
        QuantizationConfig as SRTQuantizationConfig,
    )


@dataclass
class EncoderArchConfig(ArchConfig):
    _fsdp_shard_conditions: list = field(default_factory=lambda: [])
    architectures: list[str] = field(default_factory=lambda: [])
    _supported_attention_backends: set[AttentionBackendEnum] = field(
        default_factory=lambda: {
            AttentionBackendEnum.FA,
            AttentionBackendEnum.TORCH_SDPA,
            AttentionBackendEnum.SAGE_ATTN_3,
            AttentionBackendEnum.AMX_ATTN,
        }
    )
    output_hidden_states: bool = False
    use_return_dict: bool = True


@dataclass
class TextEncoderArchConfig(EncoderArchConfig):
    vocab_size: int = 0
    hidden_size: int = 0
    num_hidden_layers: int = 0
    num_attention_heads: int = 0
    pad_token_id: int = 0
    eos_token_id: int = 0
    text_len: int = 0
    hidden_state_skip_layer: int = 0
    decoder_start_token_id: int = 0
    output_past: bool = True
    scalable_attention: bool = True
    tie_word_embeddings: bool = False
    stacked_params_mapping: list[tuple[str, str, str]] = field(
        default_factory=list
    )  # mapping from huggingface weight names to custom names
    tokenizer_kwargs: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.tokenizer_kwargs = {
            "truncation": True,
            "max_length": self.text_len,
            "return_tensors": "pt",
        }


@dataclass
class ImageEncoderArchConfig(EncoderArchConfig):
    pass


@dataclass
class AudioEncoderArchConfig(EncoderArchConfig):
    model_id: str = ""
    sample_rate: int = 16000
    video_rate: int = 30


@dataclass
class BaseEncoderOutput:
    last_hidden_state: torch.FloatTensor | None = None
    pooler_output: torch.FloatTensor | None = None
    hidden_states: tuple[torch.FloatTensor, ...] | None = None
    attentions: tuple[torch.FloatTensor, ...] | None = None
    attention_mask: torch.Tensor | None = None
    left_pad_len: int = 0


@dataclass
class EncoderConfig(ModelConfig):
    arch_config: ArchConfig = field(default_factory=EncoderArchConfig)

    prefix: str = ""
    quant_config: QuantizationConfig | SRTQuantizationConfig | None = None
    lora_config: Any | None = None

    # Parallel folding: during the encoding stage the whole DiT replica is idle,
    # so TP-shard the encoder across those otherwise-unused GPUs instead of
    # leaving it on the DiT TP group. None keeps that TP group; the other modes
    # override it with a wider group selected by finalize_encoder_folding.
    parallel_folding_mode: Literal["sp", "world", "replica"] | None = None


@dataclass
class TextEncoderConfig(EncoderConfig):
    arch_config: ArchConfig = field(default_factory=TextEncoderArchConfig)
    generation_config: dict[str, Any] = field(default_factory=dict)


@dataclass
class ImageEncoderConfig(EncoderConfig):
    arch_config: ArchConfig = field(default_factory=ImageEncoderArchConfig)


@dataclass
class AudioEncoderConfig(EncoderConfig):
    arch_config: ArchConfig = field(default_factory=AudioEncoderArchConfig)


def _compute_shared_left_pad_len(attention_mask: torch.Tensor | None) -> int:
    """Return leading all-zero left-padding column count shared across batch."""
    if (
        attention_mask is None
        or attention_mask.dim() != 2
        or attention_mask.shape[1] <= 1
    ):
        return 0
    valid_any = attention_mask.bool().any(dim=0)
    # argmax also returns zero for an all-padding mask.
    return int(valid_any.to(torch.int32).argmax().item())
