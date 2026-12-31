import json
from collections.abc import Sequence
from functools import lru_cache

import msgspec


def uses_colbert_reranker(architectures: Sequence[str] | None) -> bool:
    if not architectures or "HF_ColBERT" not in architectures:
        return False
    if architectures[0] == "HF_ColBERT":
        return True
    from sglang.srt.models.registry import ModelRegistry

    return ModelRegistry.resolve_model_cls(list(architectures))[1] == "HF_ColBERT"


class ColBERTConfig(msgspec.Struct, frozen=True):
    dim: int = 128
    query_maxlen: int = 32
    doc_maxlen: int = 180
    query_token_id: str = "[unused0]"
    doc_token_id: str = "[unused1]"
    attend_to_mask_tokens: bool = False
    mask_punctuation: bool = True

    @classmethod
    @lru_cache(maxsize=8)
    def load(cls, model_path: str, revision: str | None):
        from transformers.utils import cached_file

        metadata = cached_file(model_path, "artifact.metadata", revision=revision)
        with open(metadata, encoding="utf-8") as file:
            values = json.load(file)
        if (
            values.get("similarity", "cosine") != "cosine"
            or values.get("interaction", "colbert") != "colbert"
        ):
            raise ValueError("ColBERT reranking requires a cosine MaxSim checkpoint.")
        return msgspec.convert(values, type=cls)

    def tokenize_query_and_documents(self, tokenizer, query: str, documents: list[str]):
        def encode(texts, marker, length):
            rows = tokenizer(texts, truncation=True, max_length=length - 1)["input_ids"]
            marker_id = tokenizer.convert_tokens_to_ids(marker)
            return [[row[0], marker_id, *row[1:]] for row in rows]

        query_ids = encode([query], self.query_token_id, self.query_maxlen)[0]
        query_ids = [
            tokenizer.mask_token_id if token == tokenizer.pad_token_id else token
            for token in query_ids
        ]
        query_ids.extend(
            [tokenizer.mask_token_id] * (self.query_maxlen - len(query_ids))
        )
        return [query_ids, *encode(documents, self.doc_token_id, self.doc_maxlen)]
