from types import SimpleNamespace

import torch
from torch import nn
from transformers import BertConfig
from transformers.models.bert.modeling_bert import BertLMPredictionHead

from sglang.srt.configs.embedding_model_spec import resolve_embedding_model_spec
from sglang.srt.configs.model_config import is_generation_model
from sglang.srt.models.bert_splade import SpladePooler
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=6, suite="base-a-test-cpu")


def test_packed_splade_matches_masked_lm_scores():
    torch.manual_seed(21)
    config = BertConfig(hidden_size=12, vocab_size=19, num_attention_heads=3)
    oracle = BertLMPredictionHead(config)
    decoder = nn.Embedding(24, 12)
    decoder.tp_size = 1
    pooler = SpladePooler(config, decoder)
    pooler.transform.load_state_dict(oracle.transform.state_dict())
    with torch.no_grad():
        decoder.weight[:19].copy_(oracle.decoder.weight)
        pooler.bias.copy_(oracle.decoder.bias)
    hidden = torch.randn(9, 12)
    lengths = [1, 6, 2]
    expected = torch.stack(
        [oracle(row).relu().log1p().amax(dim=0) for row in torch.split(hidden, lengths)]
    )
    result = pooler(hidden, SimpleNamespace(extend_seq_lens_cpu=lengths)).embeddings
    assert result.is_sparse and result.shape == (3, config.vocab_size)
    torch.testing.assert_close(result.to_dense(), expected)
    spec = resolve_embedding_model_spec(
        ["BertSpladeModel"], is_embedding_requested=True, is_embedding_gemma=False
    )
    assert not spec.normalize and spec.bidirectional_attention
    assert spec.safe_disable_radix_cache and spec.safe_disable_chunked_prefill
    assert not is_generation_model(["BertSpladeModel"])


def test_sparse_embeddings_use_native_encode():
    from sglang.srt.entrypoints.openai.protocol import EmbeddingRequest
    from sglang.srt.entrypoints.openai.serving_embedding import OpenAIServingEmbedding

    manager = SimpleNamespace(
        server_args=None,
        model_config=SimpleNamespace(
            embedding_model_spec=resolve_embedding_model_spec(
                ["BertSpladeModel"],
                is_embedding_requested=False,
                is_embedding_gemma=False,
            )
        ),
    )
    handler = OpenAIServingEmbedding(manager, None)
    for fmt in ("float", "base64"):
        request = EmbeddingRequest(
            input="a search query", model="splade", encoding_format=fmt
        )
        assert "/encode" in handler._validate_request(request)
