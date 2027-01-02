from typing import Iterable

import torch
from torch import nn
from torch.nn.utils.rnn import pad_sequence
from transformers import DebertaV2Config

from sglang.srt.layers.activation import get_cross_encoder_activation_function
from sglang.srt.layers.pooler import EmbeddingPoolerOutput
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.model_loader.weight_utils import default_weight_loader
from sglang.srt.runtime_context import get_parallel


class DebertaV2ForSequenceClassification(nn.Module):
    def __init__(self, *, config: DebertaV2Config, quant_config=None, prefix=""):
        super().__init__()
        from transformers.models.deberta_v2.modeling_deberta_v2 import (
            ContextPooler,
            DebertaV2Model,
        )

        if quant_config is not None or get_parallel().tp_size != 1:
            raise ValueError(
                "DeBERTa classification supports unquantized models with TP=1."
            )
        self.deberta = DebertaV2Model(config)
        self.pooler = ContextPooler(config)
        self.classifier = nn.Linear(self.pooler.output_dim, config.num_labels)
        self.activation = nn.Identity()
        if config.num_labels == 1 and config.problem_type not in (
            "multi_label_classification",
            "single_label_classification",
        ):
            # Sentence Transformers defaults to a sigmoid for scalar rerankers.
            # Classification endpoints apply their activation to raw logits.
            self.activation = (
                get_cross_encoder_activation_function(config)
                if getattr(config, "sbert_ce_default_activation_function", None)
                else nn.Sigmoid()
            )
        self.pad_id = config.pad_token_id
        self.use_token_types = config.type_vocab_size > 0

    def get_input_embeddings(self):
        return self.deberta.get_input_embeddings()

    @torch.no_grad()
    def forward(
        self,
        input_ids,
        positions,
        forward_batch: ForwardBatch,
        input_embeds=None,
        get_embedding=True,
    ):
        lengths = forward_batch.extend_seq_lens_cpu

        def pad(values, fill=0):
            return pad_sequence(
                values.split(lengths), batch_first=True, padding_value=fill
            )

        # A real pad token can appear in a prompt. Only scheduling lengths mark
        # padding inserted to batch DeBERTa's disentangled attention.
        mask = (
            torch.arange(max(lengths), device=forward_batch.extend_seq_lens.device)
            < forward_batch.extend_seq_lens[:, None]
        )
        segments = forward_batch.token_type_ids if self.use_token_types else None
        states = self.deberta(
            input_ids=pad(input_ids, self.pad_id) if input_embeds is None else None,
            inputs_embeds=pad(input_embeds) if input_embeds is not None else None,
            attention_mask=mask,
            token_type_ids=pad(segments) if segments is not None else None,
        ).last_hidden_state
        logits = self.classifier(self.pooler(states))
        return EmbeddingPoolerOutput(
            embeddings=self.activation(logits),
            pooled_hidden_states=states[:, 0]
            if forward_batch.return_pooled_hidden_states
            else None,
        )

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]):
        params = dict(self.named_parameters())
        for name, weight in weights:
            if name == "deberta.embeddings.position_ids":
                continue
            default_weight_loader(params[name], weight)


EntryClass = DebertaV2ForSequenceClassification
