"""Embedding capabilities resolved from checkpoint configuration and server intent.

This module is deliberately declarative.  Server-argument resolution, model
implementations, documentation, and benchmarks can consume the same contract
without each reimplementing a partial list of embedding architectures.
Rerank input formatting is selected explicitly by the same resolved spec.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from enum import Enum
from typing import TYPE_CHECKING, Any

from sglang.srt.configs.nemotron35_reranker import is_nemotron35_reranker_config

if TYPE_CHECKING:
    from transformers import PretrainedConfig


class EmbeddingTask(str, Enum):
    NONE = "none"
    EMBED = "embed"
    CLASSIFY = "classify"
    TOKEN_CLASSIFY = "token_classify"


class RerankInputFormat(str, Enum):
    DEFAULT = "default"
    QUERY_DOCUMENT_CHAT = "query_document_chat"


class PoolingStrategy(str, Enum):
    MODEL_DEFINED = "model_defined"
    CLS = "cls"
    LAST = "last"
    MEAN = "mean"


class BCGPrefillPolicy(str, Enum):
    """Whether a model has a validated breakable-CUDA-graph prefill policy."""

    DEFAULT = "default"
    FULL_ENCODER = "full_encoder"


class EmbeddingExecution(str, Enum):
    """The model path that produces an embedding."""

    NONE = "none"
    ENCODER_ONLY = "encoder_only"
    DECODER_POOLING = "decoder_pooling"
    MULTIMODAL = "multimodal"
    CLASSIFICATION = "classification"


class AttentionPattern(str, Enum):
    NONE = "none"
    BIDIRECTIONAL = "bidirectional"
    CAUSAL = "causal"


class BCGEligibility(str, Enum):
    """Whether a model has a validated BCG prefill strategy."""

    DISABLED = "disabled"
    STANDARD = "standard"
    FULL_ENCODER = "full_encoder"


@dataclass(frozen=True)
class EmbeddingModelSpec:
    """Resolved capabilities for an embedding or pooling model.

    ``auto_enable_embedding`` is intentionally narrow: it is true only when a
    checkpoint unambiguously declares a pooling/embedding-only architecture.
    Decoder checkpoints trained for embeddings still require explicit user
    intent.
    """

    family: str
    task: EmbeddingTask
    execution: EmbeddingExecution
    attention: AttentionPattern
    pooling: PoolingStrategy
    normalize: bool
    postprocessor: str
    tokenizer_special_tokens: str
    supports_dimensions: bool
    supports_token_embeddings: bool
    supports_multimodal: bool
    requires_embedding_flag: bool
    auto_enable_embedding: bool
    bidirectional_attention: bool
    bcg_prefill_policy: BCGPrefillPolicy
    safe_disable_radix_cache: bool = False
    safe_disable_chunked_prefill: bool = False
    safe_disable_kv_cache: bool = False
    rerank_input_format: RerankInputFormat = RerankInputFormat.DEFAULT
    # Every attention layer is AttentionType.ENCODER_ONLY; with
    # safe_disable_kv_cache, the FA prefill backend runs without a KV pool.
    encoder_only_attention: bool = False

    @property
    def bcg_eligibility(self) -> BCGEligibility:
        if self.bcg_prefill_policy == BCGPrefillPolicy.FULL_ENCODER:
            return BCGEligibility.FULL_ENCODER
        if self.task == EmbeddingTask.EMBED:
            return BCGEligibility.STANDARD
        return BCGEligibility.DISABLED

    def as_dict(self) -> dict[str, Any]:
        """Return a stable, JSON-serializable description of this contract."""

        return {
            "family": self.family,
            "rerank_input_format": self.rerank_input_format.value,
            "task": self.task.value,
            "execution": self.execution.value,
            "attention": self.attention.value,
            "pooling": self.pooling.value,
            "normalize": self.normalize,
            "postprocessor": self.postprocessor,
            "tokenizer_special_tokens": self.tokenizer_special_tokens,
            "supports_dimensions": self.supports_dimensions,
            "supports_token_embeddings": self.supports_token_embeddings,
            "supports_multimodal": self.supports_multimodal,
            "requires_embedding_flag": self.requires_embedding_flag,
            "auto_enable_embedding": self.auto_enable_embedding,
            "bcg_eligibility": self.bcg_eligibility.value,
            "safe_disable_kv_cache": self.safe_disable_kv_cache,
            "safe_disable_radix_cache": self.safe_disable_radix_cache,
            "safe_disable_chunked_prefill": self.safe_disable_chunked_prefill,
            "encoder_only_attention": self.encoder_only_attention,
        }


_EMBEDDING_ARCHITECTURES = {
    "BertModel": ("bert", EmbeddingExecution.ENCODER_ONLY, PoolingStrategy.CLS),
    "CLIPModel": ("clip", EmbeddingExecution.MULTIMODAL, PoolingStrategy.LAST),
    "Contriever": (
        "contriever",
        EmbeddingExecution.ENCODER_ONLY,
        PoolingStrategy.MODEL_DEFINED,
    ),
    "LlamaEmbeddingModel": (
        "llama_embedding",
        EmbeddingExecution.DECODER_POOLING,
        PoolingStrategy.LAST,
    ),
    "MistralModel": (
        "mistral_embedding",
        EmbeddingExecution.DECODER_POOLING,
        PoolingStrategy.LAST,
    ),
    "XLMRobertaModel": (
        "xlm_roberta",
        EmbeddingExecution.ENCODER_ONLY,
        PoolingStrategy.CLS,
    ),
}

_CLASSIFICATION_ARCHITECTURES = {
    "BertForSequenceClassification",
    "LlamaForSequenceClassification",
    "LlamaForSequenceClassificationWithNormal_Weights",
    "Qwen2ForSequenceClassification",
    "Qwen3ForSequenceClassification",
    "XLMRobertaForSequenceClassification",
}


def _embedding_gemma2_spec() -> EmbeddingModelSpec:
    return EmbeddingModelSpec(
        family="embedding_gemma2",
        task=EmbeddingTask.EMBED,
        execution=EmbeddingExecution.MULTIMODAL,
        attention=AttentionPattern.BIDIRECTIONAL,
        pooling=PoolingStrategy.MEAN,
        normalize=True,
        postprocessor="model_defined",
        tokenizer_special_tokens="model_default",
        supports_dimensions=False,
        supports_token_embeddings=False,
        supports_multimodal=True,
        requires_embedding_flag=False,
        auto_enable_embedding=True,
        bidirectional_attention=True,
        bcg_prefill_policy=BCGPrefillPolicy.DEFAULT,
        safe_disable_radix_cache=True,
        safe_disable_chunked_prefill=True,
    )


def _embedding_gemma_spec() -> EmbeddingModelSpec:
    return EmbeddingModelSpec(
        family="embeddinggemma",
        task=EmbeddingTask.EMBED,
        execution=EmbeddingExecution.ENCODER_ONLY,
        attention=AttentionPattern.BIDIRECTIONAL,
        pooling=PoolingStrategy.MEAN,
        normalize=True,
        postprocessor="sentence_transformers",
        tokenizer_special_tokens="model_default",
        supports_dimensions=False,
        supports_token_embeddings=False,
        supports_multimodal=False,
        requires_embedding_flag=False,
        auto_enable_embedding=True,
        bidirectional_attention=True,
        bcg_prefill_policy=BCGPrefillPolicy.FULL_ENCODER,
        safe_disable_radix_cache=True,
        safe_disable_chunked_prefill=True,
        safe_disable_kv_cache=True,
    )


def _embedding_nemotron3_spec() -> EmbeddingModelSpec:
    return EmbeddingModelSpec(
        family="embedding_nemotron3",
        task=EmbeddingTask.EMBED,
        execution=EmbeddingExecution.ENCODER_ONLY,
        attention=AttentionPattern.BIDIRECTIONAL,
        pooling=PoolingStrategy.MEAN,
        normalize=True,
        postprocessor="model_defined",
        tokenizer_special_tokens="model_default",
        supports_dimensions=False,
        supports_token_embeddings=False,
        supports_multimodal=False,
        requires_embedding_flag=False,
        auto_enable_embedding=True,
        bidirectional_attention=True,
        bcg_prefill_policy=BCGPrefillPolicy.DEFAULT,
        safe_disable_radix_cache=True,
        safe_disable_chunked_prefill=True,
        safe_disable_kv_cache=True,
        encoder_only_attention=True,
    )


def _beam_token_classification_spec() -> EmbeddingModelSpec:
    return EmbeddingModelSpec(
        family="beam_token_classification",
        task=EmbeddingTask.TOKEN_CLASSIFY,
        execution=EmbeddingExecution.CLASSIFICATION,
        attention=AttentionPattern.CAUSAL,
        pooling=PoolingStrategy.MODEL_DEFINED,
        normalize=False,
        postprocessor="model_defined",
        tokenizer_special_tokens="model_default",
        supports_dimensions=False,
        supports_token_embeddings=False,
        supports_multimodal=False,
        requires_embedding_flag=False,
        auto_enable_embedding=True,
        bidirectional_attention=False,
        bcg_prefill_policy=BCGPrefillPolicy.DEFAULT,
        safe_disable_radix_cache=True,
        safe_disable_chunked_prefill=True,
    )


def _jina_ranking_spec() -> EmbeddingModelSpec:
    # Listwise reranker: scores are read at marker tokens inside one prompt,
    # so each prompt must run in one uncached prefill.
    return EmbeddingModelSpec(
        family="jina_ranking",
        task=EmbeddingTask.CLASSIFY,
        execution=EmbeddingExecution.CLASSIFICATION,
        attention=AttentionPattern.CAUSAL,
        pooling=PoolingStrategy.MODEL_DEFINED,
        normalize=False,
        postprocessor="model_defined",
        tokenizer_special_tokens="model_default",
        supports_dimensions=False,
        supports_token_embeddings=False,
        supports_multimodal=False,
        requires_embedding_flag=False,
        auto_enable_embedding=True,
        bidirectional_attention=False,
        bcg_prefill_policy=BCGPrefillPolicy.DEFAULT,
        safe_disable_radix_cache=True,
        safe_disable_chunked_prefill=True,
    )


def _native_embedding_spec(
    family: str, execution: EmbeddingExecution, pooling: PoolingStrategy
) -> EmbeddingModelSpec:
    return EmbeddingModelSpec(
        family=family,
        task=EmbeddingTask.EMBED,
        execution=execution,
        attention=(
            AttentionPattern.CAUSAL
            if execution == EmbeddingExecution.DECODER_POOLING
            else AttentionPattern.BIDIRECTIONAL
        ),
        pooling=pooling,
        normalize=True,
        postprocessor="model_defined",
        tokenizer_special_tokens="model_default",
        supports_dimensions=False,
        supports_token_embeddings=False,
        supports_multimodal=execution == EmbeddingExecution.MULTIMODAL,
        requires_embedding_flag=False,
        auto_enable_embedding=True,
        bidirectional_attention=execution != EmbeddingExecution.DECODER_POOLING,
        bcg_prefill_policy=BCGPrefillPolicy.DEFAULT,
    )


def _classification_spec(
    *, family: str, task: EmbeddingTask, requires_embedding_flag: bool
) -> EmbeddingModelSpec:
    return EmbeddingModelSpec(
        family=family,
        task=task,
        execution=EmbeddingExecution.CLASSIFICATION,
        attention=AttentionPattern.NONE,
        pooling=PoolingStrategy.MODEL_DEFINED,
        normalize=False,
        postprocessor="model_defined",
        tokenizer_special_tokens="model_default",
        supports_dimensions=False,
        supports_token_embeddings=False,
        supports_multimodal=False,
        requires_embedding_flag=requires_embedding_flag,
        auto_enable_embedding=False,
        bidirectional_attention=False,
        bcg_prefill_policy=BCGPrefillPolicy.DEFAULT,
    )


def resolved_embedding_plan(
    spec: EmbeddingModelSpec, *, config: Any, model_config: Any
) -> dict[str, Any]:
    """Combine static capabilities with the effective server configuration.

    This boundary deliberately accepts duck-typed arguments so the declarative
    registry remains independent of ServerArgs and ModelConfig import cycles.
    `config` must answer with the *resolved* configuration -- the readback
    callers pass `resolving_view(record)`, which is where a decision lives.
    """

    prefill_graph = getattr(getattr(config, "cuda_graph_config", None), "prefill", None)
    backend = getattr(prefill_graph, "backend", None)
    backend_value = getattr(backend, "value", backend)
    capture_sizes = getattr(prefill_graph, "bs", None) or []
    max_capture_tokens = getattr(prefill_graph, "max_bs", None)

    return {
        **spec.as_dict(),
        "enabled": bool(getattr(config, "is_embedding", False)),
        "supports_dimensions": bool(getattr(model_config, "is_matryoshka", False)),
        "matryoshka_dimensions": list(
            getattr(model_config, "matryoshka_dimensions", None) or []
        ),
        "bcg": {
            "prefill_backend": backend_value,
            "enabled": backend_value == "breakable",
            "capture_token_budget": max_capture_tokens,
            "capture_batch_sizes": list(capture_sizes),
        },
        "cache": {
            "kv_cache_disabled": bool(
                getattr(config, "prefill_only_disable_kv_cache", False)
            ),
            "radix_cache_disabled": bool(getattr(config, "disable_radix_cache", False)),
            "chunked_prefill_disabled": getattr(config, "chunked_prefill_size", None)
            == -1,
        },
    }


def resolve_embedding_model_spec(
    architectures: Sequence[str] | None,
    *,
    is_embedding_requested: bool,
    is_embedding_gemma: bool,
    hf_config: "PretrainedConfig | None" = None,
) -> EmbeddingModelSpec:
    """Resolve capabilities from architecture, optional checkpoint config and intent.

    Unknown architectures remain ``NONE`` unless the caller explicitly asks
    for embedding mode.  This preserves today's CausalLM behavior while
    allowing model-specific support to be added in one location.
    """

    architecture_set = set(architectures or ())

    if "EmbeddingGemma2Model" in architecture_set:
        return _embedding_gemma2_spec()

    if is_embedding_gemma:
        return _embedding_gemma_spec()

    if (
        "Mistral3ForSequenceClassification" in architecture_set
        and hf_config is not None
        and is_nemotron35_reranker_config(hf_config.to_dict())
    ):
        return EmbeddingModelSpec(
            family="mistral3_reranker",
            task=EmbeddingTask.CLASSIFY,
            execution=EmbeddingExecution.MULTIMODAL,
            attention=AttentionPattern.BIDIRECTIONAL,
            pooling=PoolingStrategy.MEAN,
            normalize=False,
            postprocessor="model_defined",
            tokenizer_special_tokens="model_default",
            supports_dimensions=False,
            supports_token_embeddings=False,
            supports_multimodal=True,
            requires_embedding_flag=False,
            auto_enable_embedding=True,
            bidirectional_attention=True,
            bcg_prefill_policy=BCGPrefillPolicy.DEFAULT,
            safe_disable_radix_cache=True,
            safe_disable_chunked_prefill=True,
            rerank_input_format=RerankInputFormat.QUERY_DOCUMENT_CHAT,
        )

    if "EmbeddingNemotron3Model" in architecture_set:
        return _embedding_nemotron3_spec()
    if "JinaForRanking" in architecture_set:
        return _jina_ranking_spec()

    if architecture_set == {"BeamForTokenClassification"}:
        return _beam_token_classification_spec()

    if architecture_set & _CLASSIFICATION_ARCHITECTURES:
        return _classification_spec(
            family="sequence_classification",
            task=EmbeddingTask.CLASSIFY,
            requires_embedding_flag=False,
        )

    for architecture, (family, execution, pooling) in _EMBEDDING_ARCHITECTURES.items():
        if architecture in architecture_set:
            return _native_embedding_spec(family, execution, pooling)

    # mixed declarations keep the non-token task
    if architecture_set and all(
        architecture.endswith("ForTokenClassification")
        for architecture in architecture_set
    ):
        return _classification_spec(
            family="token_classification",
            task=EmbeddingTask.TOKEN_CLASSIFY,
            # is_generation_model does not list these, so serving needs --is-embedding.
            requires_embedding_flag=True,
        )

    if is_embedding_requested:
        return EmbeddingModelSpec(
            family="explicit_decoder_embedding",
            task=EmbeddingTask.EMBED,
            execution=EmbeddingExecution.DECODER_POOLING,
            attention=AttentionPattern.CAUSAL,
            pooling=PoolingStrategy.MODEL_DEFINED,
            normalize=True,
            postprocessor="model_defined",
            tokenizer_special_tokens="model_default",
            supports_dimensions=False,
            supports_token_embeddings=False,
            supports_multimodal=False,
            requires_embedding_flag=True,
            auto_enable_embedding=False,
            bidirectional_attention=False,
            bcg_prefill_policy=BCGPrefillPolicy.DEFAULT,
        )

    return EmbeddingModelSpec(
        family="none",
        task=EmbeddingTask.NONE,
        execution=EmbeddingExecution.NONE,
        attention=AttentionPattern.NONE,
        pooling=PoolingStrategy.MODEL_DEFINED,
        normalize=False,
        postprocessor="none",
        tokenizer_special_tokens="model_default",
        supports_dimensions=False,
        supports_token_embeddings=False,
        supports_multimodal=False,
        requires_embedding_flag=False,
        auto_enable_embedding=False,
        bidirectional_attention=False,
        bcg_prefill_policy=BCGPrefillPolicy.DEFAULT,
    )


# Ids of <|embed_token|> and <|rerank_token|> in the Jina reranker tokenizer.
JINA_DOC_EMBED_TOKEN_ID = 151670
JINA_QUERY_EMBED_TOKEN_ID = 151671


def is_jina_ranking(spec: EmbeddingModelSpec | None) -> bool:
    return spec is not None and spec.family == "jina_ranking"


def validate_jina_rerank_markers(input_ids: Sequence[int]) -> None:
    """Marker-free input (e.g. warmup) passes; otherwise one query and >= 1 document marker."""
    num_query = input_ids.count(JINA_QUERY_EMBED_TOKEN_ID)
    num_docs = input_ids.count(JINA_DOC_EMBED_TOKEN_ID)
    if (num_query or num_docs) and (num_query != 1 or num_docs == 0):
        raise ValueError(
            "JinaForRanking needs one <|rerank_token|> and at least one "
            f"<|embed_token|>, got {num_query} and {num_docs}; use /v1/rerank."
        )
