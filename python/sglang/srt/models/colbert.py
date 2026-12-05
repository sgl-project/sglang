# SPDX-License-Identifier: Apache-2.0
import string
from collections.abc import Iterable

import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence
from transformers import BertConfig, BertModel

from sglang.srt.configs.colbert import ColBERTConfig
from sglang.srt.hf_transformers.tokenizer import get_tokenizer
from sglang.srt.layers.pooler import EmbeddingPoolerOutput
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.model_loader.weight_utils import default_weight_loader
from sglang.srt.runtime_context import get_model, get_parallel, get_serving


class HF_ColBERT(nn.Module):
    def __init__(self, *, config: BertConfig, quant_config=None, prefix: str = ""):
        super().__init__()
        if config.model_type != "bert":
            raise ValueError("This ColBERT encoder requires a BERT backbone.")
        if get_parallel().tp_size != 1 or quant_config is not None:
            raise ValueError(
                "ColBERT requires unquantized weights and tensor parallel size 1."
            )
        recipe = ColBERTConfig.load(get_model().model_path, get_model().revision)
        tokenizer = get_tokenizer(
            get_serving().tokenizer_path,
            tokenizer_mode=get_serving().tokenizer_mode,
            revision=get_model().revision,
            tokenizer_backend=get_serving().tokenizer_backend,
        )
        self.pad_id = tokenizer.pad_token_id
        self.sep_id = tokenizer.sep_token_id
        self.query_id = tokenizer.convert_tokens_to_ids(recipe.query_token_id)
        self.attend_to_mask_tokens = recipe.attend_to_mask_tokens
        keep = torch.ones(config.vocab_size, dtype=torch.bool)
        if recipe.mask_punctuation:
            punctuation_ids = tokenizer(
                list(string.punctuation), add_special_tokens=False
            )["input_ids"]
            keep[[row[0] for row in punctuation_ids]] = False
        self.register_buffer("doc_keep", keep, persistent=False)
        self.bert = BertModel(config, add_pooling_layer=False)
        self.linear = nn.Linear(config.hidden_size, recipe.dim, bias=False)

    @torch.no_grad()
    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        input_embeds=None,
        get_embedding: bool = False,
    ):
        assert get_embedding
        ids = pad_sequence(
            input_ids.split(forward_batch.extend_seq_lens_cpu),
            batch_first=True,
            padding_value=self.pad_id,
        )
        columns = torch.arange(ids.shape[1], device=ids.device)
        valid = columns < forward_batch.extend_seq_lens[:, None]
        query = (ids[:, 1:2] == self.query_id).any(dim=1, keepdim=True)
        attention = valid
        if not self.attend_to_mask_tokens:
            # Expansion tokens produce query vectors, but never act as attention keys.
            last_sep = torch.where(ids == self.sep_id, columns, -1).amax(
                dim=1, keepdim=True
            )
            attention = valid & ~(query & (columns > last_sep))
        states = self.bert(input_ids=ids, attention_mask=attention).last_hidden_state
        vectors = F.normalize(self.linear(states), dim=-1)
        keep = valid & (ids != self.pad_id) & (query | self.doc_keep[ids])
        return EmbeddingPoolerOutput(
            embeddings=[row[mask] for row, mask in zip(vectors, keep)]
        )

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]):
        params = dict(self.named_parameters())
        for name, weight in weights:
            if name == "bert.embeddings.position_ids" or name.startswith(
                "bert.pooler."
            ):
                continue
            default_weight_loader(params[name], weight)


EntryClass = HF_ColBERT
