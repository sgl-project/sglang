import sys
from types import SimpleNamespace

import pytest
import torch
from transformers import DebertaV2Config
from transformers import DebertaV2ForSequenceClassification as HfClassifier

from sglang.srt.configs.embedding_model_spec import (
    EmbeddingTask,
    resolve_embedding_model_spec,
)
from sglang.srt.configs.model_config import is_generation_model
from sglang.srt.models.registry import ModelRegistry
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=8, suite="base-a-test-cpu")


def test_deberta_classifier_uses_full_prefill():
    name = "DebertaV2ForSequenceClassification"
    for architectures in ([name], ["UnregisteredDebertaVariant", name]):
        assert ModelRegistry.resolve_model_cls(list(architectures))[1] == name
        spec = resolve_embedding_model_spec(
            architectures, is_embedding_requested=False, is_embedding_gemma=False
        )
        assert spec.task == EmbeddingTask.CLASSIFY
        assert spec.auto_enable_embedding
        assert spec.safe_disable_chunked_prefill and spec.safe_disable_radix_cache
        assert not is_generation_model(architectures)
    assert is_generation_model(["LlamaForCausalLM", name])


@pytest.mark.parametrize(
    "labels,problem_type,explicit_activation,want_sigmoid",
    [
        (1, None, None, True),
        (1, None, "torch.nn.modules.linear.Identity", False),
        (1, "multi_label_classification", None, False),
        (3, None, "torch.nn.modules.activation.Softmax", False),
    ],
)
def test_packed_pairs_match_checkpoint_classifier(
    labels, problem_type, explicit_activation, want_sigmoid, request
):
    from sglang.srt.models.deberta_v2 import DebertaV2ForSequenceClassification

    torch.manual_seed(42)
    config = DebertaV2Config(
        vocab_size=37,
        hidden_size=12,
        num_attention_heads=3,
        num_hidden_layers=2,
        intermediate_size=20,
        relative_attention=True,
        pos_att_type=["p2c", "c2p"],
        type_vocab_size=2,
        max_position_embeddings=32,
        num_labels=labels,
        problem_type=problem_type,
        sbert_ce_default_activation_function=explicit_activation,
    )
    from sglang.srt.runtime_context import reset_context
    from sglang.srt.server_args import ServerArgs
    from sglang.test.parallel_groups import publish

    reset_context()
    request.addfinalizer(reset_context)
    publish(ServerArgs(model_path="dummy", device="cpu"), role="test")
    native = DebertaV2ForSequenceClassification(config=config).eval()
    reference = HfClassifier(config).eval()
    native.load_weights(reference.named_parameters())
    lengths = [5, 3]
    tokens = torch.tensor([[1, 2, 0, 5, 2], [1, 8, 2, 0, 0]])
    segments = torch.tensor([[0, 0, 0, 1, 1], [0, 0, 1, 0, 0]])
    valid = torch.arange(tokens.shape[1]) < torch.tensor(lengths)[:, None]
    batch = SimpleNamespace(
        extend_seq_lens_cpu=lengths,
        extend_seq_lens=torch.tensor(lengths),
        token_type_ids=segments[valid],
        return_pooled_hidden_states=True,
    )
    with torch.inference_mode():
        out = native(tokens[valid], None, batch, get_embedding=True)
        embedded = native.get_input_embeddings()(tokens[valid])
        via_embeddings = native(None, None, batch, input_embeds=embedded)
        torch.testing.assert_close(via_embeddings.embeddings, out.embeddings)
        oracle = reference(
            input_ids=tokens,
            attention_mask=valid,
            token_type_ids=segments,
            output_hidden_states=True,
        )
    torch.testing.assert_close(
        out.embeddings, oracle.logits.sigmoid() if want_sigmoid else oracle.logits
    )
    torch.testing.assert_close(out.pooled_hidden_states, oracle.hidden_states[-1][:, 0])


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
