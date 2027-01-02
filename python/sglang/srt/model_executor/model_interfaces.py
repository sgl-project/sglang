"""Model input preparation and context-parallel capabilities."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import TYPE_CHECKING, Optional, Tuple, Union

if TYPE_CHECKING:
    import torch

    from sglang.srt.layers.logits_processor import LogitsMetadata
    from sglang.srt.model_executor.forward_batch_info import ForwardBatch


class LanguageModelInputPreparation:
    """Opt in to preparing global model inputs before CP sharding.

    The default is the identity preparation used by text-only models.
    """

    def prepare_language_model_inputs(
        self,
        input_ids: torch.Tensor,
        forward_batch: ForwardBatch,
        input_embeds: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        return input_ids, input_embeds


def prepare_language_model_inputs(
    model,
    input_ids: torch.Tensor,
    forward_batch: ForwardBatch,
    input_embeds: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Dispatch only to models that explicitly declare input preparation."""
    if isinstance(model, LanguageModelInputPreparation):
        return model.prepare_language_model_inputs(
            input_ids, forward_batch, input_embeds
        )
    return input_ids, input_embeds


@dataclass
class CPLogitsInputs:
    input_ids: torch.Tensor
    logits_metadata: Union[ForwardBatch, LogitsMetadata]
    hidden_states_token_indices: Optional[torch.Tensor] = None


class CPBoundedTailLogits(ABC):
    """Opt in to adapting global CP outputs to a model's bounded logits tail."""

    @abstractmethod
    def prepare_cp_logits_inputs(
        self, input_ids: torch.Tensor, forward_batch: ForwardBatch
    ) -> CPLogitsInputs:
        """Return model-owned logits inputs and the optional output row mapping."""
        raise NotImplementedError


def prepare_extend_input_embeds(
    model: torch.nn.Module, forward_batch: ForwardBatch, dtype: torch.dtype
) -> Optional[torch.Tensor]:
    input_embeds = forward_batch.input_embeds
    if input_embeds is not None:
        input_embeds = input_embeds.to(dtype)
    if (
        forward_batch.replace_embeds is not None
        and forward_batch.replace_positions is not None
        and not (
            getattr(model, "applies_embed_overrides_in_mm_embedding", False)
            and forward_batch.contains_mm_inputs()
        )
    ):
        if input_embeds is None:
            input_embeds = model.get_input_embeddings()(forward_batch.input_ids)
        input_embeds[forward_batch.replace_positions] = forward_batch.replace_embeds.to(
            input_embeds.dtype
        )
    return input_embeds
