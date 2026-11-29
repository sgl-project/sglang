"""BERT masked-language-model checkpoints trained for SPLADE lexical retrieval."""

import json
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn
from transformers.utils.hub import cached_file

from sglang.srt.distributed.communication_op import tensor_model_parallel_all_gather
from sglang.srt.layers.pooler import EmbeddingPoolerOutput
from sglang.srt.layers.vocab_parallel_embedding import VocabParallelEmbedding
from sglang.srt.model_loader.weight_utils import default_weight_loader
from sglang.srt.models.bert import BertModel


def _check_splade_pooling(model_path, revision):
    def read(filename):
        return json.loads(
            Path(cached_file(model_path, filename, revision=revision)).read_text(
                encoding="utf-8"
            )
        )

    modules = read("modules.json")
    if [m["type"].split(".")[-1] for m in modules] != [
        "MLMTransformer",
        "SpladePooling",
    ]:
        raise ValueError("Expected a BERT MLMTransformer and a SpladePooling module")
    config = read(f"{modules[1]['path']}/config.json")
    if config["pooling_strategy"] != "max" or config["activation_function"] != "relu":
        raise ValueError("BERT SPLADE requires max pooling and ReLU activation")


class SpladePooler(nn.Module):
    def __init__(self, config, decoder):
        super().__init__()
        from transformers.models.bert.modeling_bert import BertPredictionHeadTransform

        self.transform = BertPredictionHeadTransform(config)
        self.decoder = decoder
        self.vocab_size = config.vocab_size
        self.bias = nn.Parameter(torch.zeros(config.vocab_size))

    def forward(self, hidden_states, forward_batch):
        hidden_states = self.transform(hidden_states)
        # Reduce each document before gathering vocab shards or applying the
        # monotonic log1p(ReLU). Only one document's token logits are live at a time.
        maxima = torch.stack(
            [
                F.linear(tokens, self.decoder.weight).amax(dim=0)
                for tokens in hidden_states.split(forward_batch.extend_seq_lens_cpu)
            ]
        )
        if self.decoder.tp_size > 1:
            maxima = tensor_model_parallel_all_gather(maxima)
        scores = (maxima[:, : self.vocab_size] + self.bias).relu().log1p()
        return EmbeddingPoolerOutput(embeddings=scores.to_sparse())


class BertSpladeModel(BertModel):
    def __init__(
        self, *, config, sparse_head, model_path, quant_config=None, prefix=""
    ):
        _check_splade_pooling(model_path, getattr(config, "_commit_hash", None))
        super().__init__(config=config, quant_config=quant_config, prefix=prefix)
        decoder = (
            self.embeddings.word_embeddings
            if config.tie_word_embeddings
            else VocabParallelEmbedding(config.vocab_size, config.hidden_size)
        )
        self.pooler = SpladePooler(config, decoder)

    def load_weights(self, weights):
        def backbone_weights():
            for name, weight in weights:
                if name.startswith("bert."):
                    yield name.removeprefix("bert."), weight
                elif name == "cls.predictions.decoder.weight":
                    param = self.pooler.decoder.weight
                    param.weight_loader(param, weight)
                elif name in ("cls.predictions.bias", "cls.predictions.decoder.bias"):
                    default_weight_loader(self.pooler.bias, weight)
                elif name.startswith("cls.predictions.transform."):
                    param = self.pooler.transform.get_parameter(
                        name.removeprefix("cls.predictions.transform.")
                    )
                    default_weight_loader(param, weight)

        return super().load_weights(backbone_weights())


EntryClass = BertSpladeModel
