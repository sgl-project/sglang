"""pplx-embed-v2-late: a Qwen3.5 backbone exported as a Sentence Transformers
MultiVectorEncoder (late interaction), with one normalized vector per token.

The export is ``Transformer -> Dense -> MultiVectorMask -> Normalize``. A request
names its task the way the reference does, by starting with the query or document
prompt, which the tokenizer keeps as one marker token.
"""

import json
from functools import lru_cache
from typing import List, Optional, Sequence

import msgspec
from tokenizers import Tokenizer
from transformers.utils import cached_file

PPLX_EMBED_V2_LATE_ARCH = "PplxEmbedV2LateModel"

# The module pipeline this server reproduces, in modules.json order.
_MODULE_TYPES = (
    "sentence_transformers.base.modules.transformer.Transformer",
    "sentence_transformers.base.modules.dense.Dense",
    "sentence_transformers.multi_vector_encoder.modules.MultiVectorMask",
    "sentence_transformers.base.modules.Normalize",
)
_IDENTITY = "torch.nn.modules.linear.Identity"


class MultiVectorEncoderSpec(msgspec.Struct, frozen=True, kw_only=True):
    """What serving reads from the checkpoint's Sentence Transformers export."""

    hidden_size: int
    embedding_dim: int
    # Repo-relative safetensors file of the Dense projection.
    dense_weights_file: str
    query_token_id: int
    document_token_id: int
    query_length: int
    document_length: int
    # The reference's cut for a prompt without a task: its tokenizer's
    # model_max_length, None when the tokenizer sets none.
    max_seq_length: Optional[int]
    # Tokens a document does not score, as MultiVectorMask resolves its skiplist.
    skiplist_token_ids: tuple[int, ...]
    # Where the backbone's layer_types place full attention.
    full_attention_interval: int

    def task_length(self, first_token_id: int) -> Optional[int]:
        """The reference's token limit for a prompt starting with first_token_id."""
        if first_token_id == self.query_token_id:
            return self.query_length
        if first_token_id == self.document_token_id:
            return self.document_length
        return self.max_seq_length


def _load_json(model_path: str, revision: Optional[str], filename: str) -> dict:
    with open(cached_file(model_path, filename, revision=revision)) as f:
        return json.load(f)


@lru_cache
def load_multi_vector_encoder(
    model_path: str, revision: Optional[str]
) -> Optional[MultiVectorEncoderSpec]:
    """The export of a MultiVectorEncoder checkpoint, None for any other checkpoint."""
    path = cached_file(
        model_path,
        "config_sentence_transformers.json",
        revision=revision,
        _raise_exceptions_for_missing_entries=False,
        _raise_exceptions_for_connection_errors=False,
    )
    if path is None:
        return None
    with open(path) as f:
        st_config = json.load(f)
    if st_config.get("model_type") != "MultiVectorEncoder":
        return None
    # Without a task, the reference applies the default prompt, which a marker cannot name.
    if st_config.get("default_prompt_name") is not None:
        raise ValueError(
            "A MultiVectorEncoder with a default_prompt_name is not supported"
        )
    prompts = st_config.get("prompts") or {}
    if not {"query", "document"} <= prompts.keys():
        raise ValueError(
            "A MultiVectorEncoder without query and document prompts is not supported"
        )

    modules = _load_json(model_path, revision, "modules.json")
    if tuple(module["type"] for module in modules) != _MODULE_TYPES:
        raise ValueError(
            "Only a MultiVectorEncoder of Transformer, Dense, MultiVectorMask and "
            f"Normalize is supported, got {[module['type'] for module in modules]}"
        )
    _, dense_module, mask_module, _ = modules
    dense = _load_json(model_path, revision, f"{dense_module['path']}/config.json")
    if (
        dense["bias"]
        or dense["activation_function"] != _IDENTITY
        or dense.get("use_residual", False)
    ):
        raise ValueError(
            "Only a Dense projection without bias, activation or residual is supported"
        )
    mask = _load_json(model_path, revision, f"{mask_module['path']}/config.json")
    if mask["skiplist_tasks"] != ["document"] or mask["keep_only_token_ids"]:
        raise ValueError(
            "Only a MultiVectorMask that skips tokens of documents alone is supported"
        )
    sbert = _load_json(model_path, revision, "sentence_bert_config.json")
    if sbert.get("query_expansion") is not None:
        raise ValueError("A MultiVectorEncoder with query expansion is not supported")

    tokenizer = Tokenizer.from_file(
        cached_file(model_path, "tokenizer.json", revision=revision)
    )
    tokenizer_config = _load_json(model_path, revision, "tokenizer_config.json")
    text_config = _load_json(model_path, revision, "config.json").get("text_config")
    if text_config is None or "layer_types" not in text_config:
        raise ValueError(
            "A MultiVectorEncoder whose config.json has no text_config.layer_types "
            "is not supported"
        )
    return MultiVectorEncoderSpec(
        hidden_size=dense["in_features"],
        embedding_dim=dense["out_features"],
        dense_weights_file=f"{dense_module['path']}/model.safetensors",
        query_token_id=_single_token_id(tokenizer, prompts["query"]),
        document_token_id=_single_token_id(tokenizer, prompts["document"]),
        query_length=sbert["query_length"],
        document_length=sbert["document_length"],
        # A saved max_seq_length replaces the tokenizer's. The reference also caps it
        # at a top-level max_position_embeddings, which a Qwen3.5 config does not have.
        max_seq_length=sbert.get("max_seq_length")
        or tokenizer_config.get("model_max_length"),
        skiplist_token_ids=tuple(
            _single_token_id(tokenizer, word) for word in mask["skiplist_words"]
        ),
        full_attention_interval=full_attention_interval(text_config["layer_types"]),
    )


def _single_token_id(tokenizer: Tokenizer, token: str) -> int:
    token_id = tokenizer.token_to_id(token)
    if token_id is None:
        raise ValueError(f"{token!r} is not a single token of this tokenizer")
    return token_id


def full_attention_interval(layer_types: Sequence[str]) -> int:
    """The full_attention_interval that puts full attention where layer_types does.

    The Qwen3.5 layer layout follows full_attention_interval, while the reference
    follows layer_types; pplx-embed-v2-late declares an interval its layer_types do not.
    """
    if set(layer_types) == {"linear_attention", "full_attention"}:
        interval = layer_types.index("full_attention") + 1
        if all(
            (layer == "full_attention") == ((i + 1) % interval == 0)
            for i, layer in enumerate(layer_types)
        ):
            return interval
    raise ValueError(
        f"layer_types {list(layer_types)} do not repeat a linear attention block "
        "that ends in full attention"
    )


def prepare_multi_vector_prompt(
    spec: MultiVectorEncoderSpec, *, input_ids: List[int], has_non_text_input: bool
) -> List[int]:
    """The prompt the reference encodes: text only, cut to its task's length."""
    if has_non_text_input:
        raise ValueError(
            "pplx-embed-v2-late is served for text only; send text or input_ids"
        )
    limit = spec.task_length(input_ids[0]) if input_ids else None
    return input_ids if limit is None else input_ids[:limit]
