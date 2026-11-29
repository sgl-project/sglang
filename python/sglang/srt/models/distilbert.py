# SPDX-License-Identifier: Apache-2.0
from collections.abc import Iterable

import torch
from torch import nn
from transformers import BertConfig, DistilBertConfig

from sglang.srt.layers.pooler import (
    EmbeddingPoolerOutput,
    PoolingType,
    pool_hidden_states,
)
from sglang.srt.layers.quantization.base_config import QuantizationConfig
from sglang.srt.layers.utils.common import add_prefix
from sglang.srt.layers.vocab_parallel_embedding import VocabParallelEmbedding
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.model_loader.weight_utils import default_weight_loader
from sglang.srt.models.bert import BertEncoder
from sglang.srt.models.utils import WeightsMapper


class DistilBertForSequenceClassification(nn.Module):
    def __init__(
        self,
        *,
        config: DistilBertConfig,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
    ):
        super().__init__()
        self.word_embeddings = VocabParallelEmbedding(config.vocab_size, config.dim)
        self.position_embeddings = nn.Embedding(
            config.max_position_embeddings, config.dim
        )
        self.LayerNorm = nn.LayerNorm(config.dim, eps=1e-12)
        # DistilBERT uses the same post-norm attention/FFN blocks as BERT.
        encoder_config = BertConfig(
            hidden_size=config.dim,
            intermediate_size=config.hidden_dim,
            num_attention_heads=config.n_heads,
            num_hidden_layers=config.n_layers,
            hidden_act=config.activation,
            layer_norm_eps=1e-12,
        )
        self.encoder = BertEncoder(
            encoder_config,
            quant_config,
            prefix=add_prefix("distilbert.transformer", prefix),
        )
        self.pre_classifier = nn.Linear(config.dim, config.dim)
        self.classifier = nn.Linear(config.dim, config.num_labels)

    @torch.no_grad()
    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        input_embeds: torch.Tensor | None = None,
        get_embedding: bool = False,
    ) -> EmbeddingPoolerOutput:
        assert get_embedding
        tokens = (
            self.word_embeddings(input_ids) if input_embeds is None else input_embeds
        )
        hidden_states = self.LayerNorm(tokens + self.position_embeddings(positions))
        hidden_states = self.encoder(hidden_states, forward_batch)
        pooled = pool_hidden_states(PoolingType.CLS, hidden_states, forward_batch)
        logits = self.classifier(torch.relu(self.pre_classifier(pooled)))
        return EmbeddingPoolerOutput(
            embeddings=logits,
            pooled_hidden_states=pooled
            if forward_batch.return_pooled_hidden_states
            else None,
        )

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]):
        mapper = WeightsMapper(
            orig_to_new_prefix={
                "distilbert.embeddings.": "",
                "distilbert.transformer.": "encoder.",
            },
            orig_to_new_substr={
                ".attention.out_lin.": ".attention.output.dense.",
                ".sa_layer_norm.": ".attention.output.LayerNorm.",
                ".ffn.lin1.": ".intermediate.dense.",
                ".ffn.lin2.": ".output.dense.",
                ".output_layer_norm.": ".output.LayerNorm.",
            },
        )
        params = dict(self.named_parameters())
        for name, weight in mapper.apply(weights):
            projection = name.split(".")[-2]
            if projection in ("q_lin", "k_lin", "v_lin"):
                name = name.replace(f".{projection}.", ".self_attn.qkv_proj.")
                param = params[name]
                param.weight_loader(param, weight, projection[0])
            else:
                param = params[name]
                getattr(param, "weight_loader", default_weight_loader)(param, weight)


EntryClass = DistilBertForSequenceClassification
