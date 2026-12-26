# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Copyright 2026 The SwissAI Initiative
"""Inference-only discrete image/audio fusion for Apertus 1.5."""

import copy
from array import array
from collections.abc import Callable, Iterable
from typing import TYPE_CHECKING, List, Optional, Tuple

import torch
import torch.nn.functional as F
from torch import nn

from sglang.srt.layers.logits_processor import (
    LogitsMetadata,
    LogitsProcessor,
    LogitsProcessorOutput,
)
from sglang.srt.layers.utils import PPMissingLayer
from sglang.srt.layers.utils.common import add_prefix
from sglang.srt.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
)
from sglang.srt.managers.mm_utils import general_mm_embed_routine, pad_mm_tokens
from sglang.srt.managers.req_types import MultimodalDataItem, MultimodalInputs
from sglang.srt.model_executor.forward_batch_info import ForwardBatch, PPProxyTensors
from sglang.srt.model_loader.utils import set_default_torch_dtype
from sglang.srt.model_loader.weight_utils import default_weight_loader
from sglang.srt.models.apertus import ApertusForCausalLM
from sglang.srt.multimodal.modality import MultimodalInputFormat
from sglang.srt.runtime_context import get_parallel

if TYPE_CHECKING:
    from transformers import Apertus1p5Config

_DEFAULT_IMAGE_TOKEN_OFFSET = 131272
_DEFAULT_AUDIO_TOKEN_OFFSET = 262344


class _ApertusLogitsProcessor(LogitsProcessor):
    """Logits-processing hook that preserves the base behavior for Apertus.

    It pads logits for input-only image and audio IDs so every logits consumer
    sees the full Apertus input vocabulary.
    """

    def __init__(self, config, input_vocab_size: int) -> None:
        super().__init__(config)
        self.input_vocab_size = input_vocab_size

    def _get_logits(
        self,
        hidden_states: torch.Tensor,
        lm_head: VocabParallelEmbedding,
        logits_metadata: LogitsMetadata,
        embedding_bias: Optional[torch.Tensor] = None,
        use_logits_buffer: bool = True,
    ) -> torch.Tensor:
        logits = super()._get_logits(
            hidden_states,
            lm_head,
            logits_metadata,
            embedding_bias=embedding_bias,
            use_logits_buffer=use_logits_buffer,
        )
        # Pad input-only IDs with the dtype's minimum finite value so repetition
        # penalties and other sampling operations can use the full input vocabulary.
        if logits.shape[-1] < self.input_vocab_size:
            logits = F.pad(
                logits,
                (0, self.input_vocab_size - logits.shape[-1]),
                value=torch.finfo(logits.dtype).min,
            )
        return logits


class Apertus1p5ForConditionalGeneration(ApertusForCausalLM):
    """Apertus 1.5 with discrete vision and audio codes embedded by Apertus."""

    def __init__(
        self,
        config: "Apertus1p5Config",
        quant_config=None,
        prefix: str = "",
    ) -> None:
        super().__init__(config.text_config, quant_config=quant_config, prefix=prefix)

        self.vision_tower: nn.Module | None = None
        self.audio_tower: nn.Module | None = None
        if self.pp_group.is_first_rank:
            from transformers import (
                Apertus1p5VisionTokenizerModel,
                WavTokenizerEncoderModel,
            )

            # Both tokenizers assign discrete codes by nearest-neighbour/argmax.
            # Keeping them in fp32 is required for checkpoint parity.
            with set_default_torch_dtype(torch.float32):
                self.vision_tower = Apertus1p5VisionTokenizerModel(config.vision_config)
                self.audio_tower = WavTokenizerEncoderModel(config.audio_config)

        self.image_token_offset = getattr(
            config, "image_token_offset", _DEFAULT_IMAGE_TOKEN_OFFSET
        )
        self.audio_token_offset = getattr(
            config, "audio_token_offset", _DEFAULT_AUDIO_TOKEN_OFFSET
        )
        self._input_vocab_size = config.text_config.vocab_size
        self._output_vocab_size = getattr(
            config.text_config,
            "output_vocab_size",
            self._input_vocab_size,
        )
        self._pad_logits_to_input_vocab = (
            self._output_vocab_size != self._input_vocab_size
        )

        if not self.pp_group.is_last_rank:
            self.lm_head = PPMissingLayer()
        elif self._pad_logits_to_input_vocab:
            if self.config.tie_word_embeddings:
                raise ValueError(
                    "Apertus 1.5 cannot tie a pruned LM head to input embeddings."
                )
            # Apertus accepts image, audio, and text IDs but generates text only,
            # so the output vocabulary omits the image and audio ID ranges.
            self.lm_head = ParallelLMHead(
                self._output_vocab_size,
                self.config.hidden_size,
                quant_config=quant_config,
                prefix=add_prefix("lm_head", prefix),
                use_attn_tp_group=get_parallel().enable_dp_lm_head,
            )
            logits_config = copy.copy(self.config)
            logits_config.vocab_size = self._output_vocab_size
            self.logits_processor = _ApertusLogitsProcessor(
                logits_config, self._input_vocab_size
            )

    def pad_input_ids(self, input_ids: array, mm_inputs: MultimodalInputs) -> array:
        return pad_mm_tokens(input_ids, mm_inputs)

    def _embed_code_ids(self, ids_per_item: List[torch.Tensor]) -> torch.Tensor:
        return self.model.embed_tokens(torch.cat(ids_per_item))

    def _get_media_feature(
        self,
        items: List[MultimodalDataItem],
        encode: Callable[[torch.Tensor], torch.Tensor],
    ) -> torch.Tensor:
        # Encode each raw item separately for HF parity, then look up all codes once.
        supplied = MultimodalInputFormat.PRECOMPUTED_EMBEDDING
        ids = [encode(item.feature) for item in items if item.format != supplied]
        if not ids:
            # A cache entry must outlive the input CUDA IPC lease.
            return torch.cat([item.feature for item in items])
        embeddings = self._embed_code_ids(ids)
        if len(ids) == len(items):
            return embeddings

        # Different requests can supply embeddings and encoder inputs in one batch.
        rows = iter(embeddings.split([x.numel() for x in ids]))
        return torch.cat(
            [
                item.feature.to(embeddings) if item.format == supplied else next(rows)
                for item in items
            ]
        )

    def get_image_feature(self, items: List[MultimodalDataItem]) -> torch.Tensor:
        return self._get_media_feature(items, self._image_code_ids)

    @torch.inference_mode()
    def _image_code_ids(self, image: torch.Tensor) -> torch.Tensor:
        image = image[None].to(next(self.vision_tower.parameters()))
        output = self.vision_tower.encode(image)
        return output.image_tokens.flatten().long() + self.image_token_offset

    def get_audio_feature(self, items: List[MultimodalDataItem]) -> torch.Tensor:
        return self._get_media_feature(items, self._audio_code_ids)

    @torch.inference_mode()
    def _audio_code_ids(self, audio: torch.Tensor) -> torch.Tensor:
        audio = audio[None, None].to(next(self.audio_tower.parameters()))
        output = self.audio_tower.encode(audio, return_dict=True)
        return output.audio_codes.flatten().long() + self.audio_token_offset

    @torch.no_grad()
    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        input_embeds: torch.Tensor = None,
        get_embedding: bool = False,
        pp_proxy_tensors: Optional[PPProxyTensors] = None,
    ) -> LogitsProcessorOutput:
        # Text-only requests with input_embeds carry dummy token IDs.
        if input_embeds is not None and not forward_batch.contains_mm_inputs():
            hidden_states = self.model(
                input_ids=input_ids,
                positions=positions,
                forward_batch=forward_batch,
                input_embeds=input_embeds,
                pp_proxy_tensors=pp_proxy_tensors,
            )
        else:
            hidden_states = general_mm_embed_routine(
                input_ids=input_ids,
                forward_batch=forward_batch,
                language_model=self.model,
                multimodal_model=self,
                positions=positions,
                pp_proxy_tensors=pp_proxy_tensors,
            )

        aux_hidden_states = None
        if self.capture_aux_hidden_states:
            hidden_states, aux_hidden_states = hidden_states

        if self.pp_group.is_last_rank:
            if not get_embedding:
                return self.logits_processor(
                    input_ids,
                    hidden_states,
                    self.lm_head,
                    forward_batch,
                    aux_hidden_states,
                )
            else:
                return self.pooler(hidden_states, forward_batch)
        else:
            return hidden_states

    def load_weights(self, weights: Iterable[Tuple[str, torch.Tensor]]):
        """Load multimodal tokenizer tensors and delegate language weights to the parent."""
        component_tensors = {}
        if self.pp_group.is_first_rank:
            # Load vision and audio tower parameters here. Include buffers because
            # the audio tower has checkpointed buffers in addition to parameters.
            for component_name, component in (
                ("vision_tower", self.vision_tower),
                ("audio_tower", self.audio_tower),
            ):
                if component is not None:
                    component_tensors.update(
                        {
                            f"{component_name}.{name}": tensor
                            for name, tensor in component.named_parameters()
                        }
                    )
                    component_tensors.update(
                        {
                            f"{component_name}.{name}": tensor
                            for name, tensor in component.named_buffers()
                        }
                    )

        def remapped_weights():
            # Map checkpoint names to the module names used by this implementation.
            for name, weight in weights:
                if name.startswith("model.language_model."):
                    name = "model." + name[len("model.language_model.") :]
                elif name.startswith("model.vision_tokenizer."):
                    name = "vision_tower." + name[len("model.vision_tokenizer.") :]
                elif name.startswith("model.audio_tokenizer."):
                    name = "audio_tower." + name[len("model.audio_tokenizer.") :]

                yield name, weight

        def load_component_weight(name: str, weight: torch.Tensor) -> bool:
            # Consume vision/audio tensors here; let language-model tensors pass through.
            if not name.startswith(("vision_tower.", "audio_tower.")):
                return False

            if not self.pp_group.is_first_rank:
                return True

            component_tensor = component_tensors.get(name)
            if component_tensor is None:
                raise ValueError(
                    f"No vision/audio tensor matches checkpoint key: {name}"
                )
            weight_loader = getattr(
                component_tensor, "weight_loader", default_weight_loader
            )
            weight_loader(component_tensor, weight)
            return True

        def filter_language_weights():
            # Remove already-loaded multimodal tensors before delegating to the parent.
            for name, weight in remapped_weights():
                if not load_component_weight(name, weight):
                    yield name, weight

        return super().load_weights(filter_language_weights())


EntryClass = [Apertus1p5ForConditionalGeneration]
