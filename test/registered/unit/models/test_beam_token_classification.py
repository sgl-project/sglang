import asyncio
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch import nn

from sglang.srt.configs.beam import BeamConfig
from sglang.srt.configs.embedding_model_spec import resolve_embedding_model_spec
from sglang.srt.entrypoints.openai.protocol import ClassifyRequest
from sglang.srt.entrypoints.openai.serving_classify import OpenAIServingClassify
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.models.beam import BeamForTokenClassification
from sglang.srt.runtime_context import get_context
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


def _tiny_config(layer_types=("sliding_attention", "full_attention")):
    return BeamConfig(
        architectures=["BeamForTokenClassification"],
        vocab_size=16,
        hidden_size=8,
        intermediate_size=16,
        num_hidden_layers=len(layer_types),
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=4,
        layer_types=list(layer_types),
        mlp_layer_types=["dense"] * len(layer_types),
        num_experts=4,
        num_experts_per_tok=2,
        n_group=1,
        topk_group=1,
        num_labels=3,
    )


class _TinyBackbone(nn.Module):
    def __init__(self, config, quant_config=None, prefix=""):
        super().__init__()
        self.start_layer, self.end_layer = 0, config.num_hidden_layers
        self.pp_group = SimpleNamespace(is_first_rank=True, is_last_rank=True)
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)

    def forward(self, input_ids, positions, forward_batch, input_embeds=None):
        return self.embed_tokens(input_ids) if input_embeds is None else input_embeds


def _prefill_batch(lengths, prefixes=None):
    return SimpleNamespace(
        forward_mode=ForwardMode.EXTEND,
        extend_seq_lens_cpu=lengths,
        extend_prefix_lens_cpu=[0] * len(lengths) if prefixes is None else prefixes,
    )


class TestBeamTokenClassification(CustomTestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.enterContext(
            get_context().override_server_args(model_path="dummy", device="cpu")
        )
        self.enterContext(patch("sglang.srt.models.beam.BeamModel", _TinyBackbone))
        self.config = _tiny_config()
        self.model = BeamForTokenClassification(self.config).bfloat16().eval()
        with torch.no_grad():
            self.model.score.weight.normal_(std=0.02)
            self.model.score.bias.normal_(std=0.02)

    def test_batched_rows_match_each_request_alone(self):
        lengths = [2, 1, 5]
        input_ids = torch.randint(0, self.config.vocab_size, (sum(lengths),))
        batched = self.model(
            input_ids, torch.arange(sum(lengths)), _prefill_batch(lengths)
        )
        self.assertEqual(
            [tuple(rows.shape) for rows in batched.embeddings],
            [(2, 3), (1, 3), (5, 3)],
        )
        for tokens, rows in zip(
            input_ids.split(lengths), batched.embeddings, strict=True
        ):
            alone = self.model(
                tokens, torch.arange(len(tokens)), _prefill_batch([len(tokens)])
            )
            torch.testing.assert_close(rows, alone.embeddings[0], rtol=0, atol=0)

    def test_prefill_graph_padding_is_excluded_from_each_result(self):
        lengths = [2, 3]
        tokens = torch.tensor([1, 2, 3, 4, 5])
        padded = torch.tensor([1, 2, 3, 4, 5, 9, 9, 9])
        outputs = self.model(
            padded, torch.arange(8), _prefill_batch(lengths)
        ).embeddings
        self.assertEqual(len(outputs), len(lengths))
        for rows, ids in zip(outputs, tokens.split(lengths), strict=True):
            alone = self.model(ids, torch.arange(len(ids)), _prefill_batch([len(ids)]))
            torch.testing.assert_close(rows, alone.embeddings[0], rtol=0, atol=0)


class _BeamTokenizerManager:
    def __init__(self, model, config):
        self.model = model
        self.model_config = SimpleNamespace(
            hf_config=config,
            embedding_model_spec=resolve_embedding_model_spec(
                config.architectures,
                is_embedding_requested=False,
                is_embedding_gemma=False,
            ),
        )
        self.served_model_name = "reflection/Iris-Content-Guard"
        self.model_path = "/models/iris-content-guard"
        self.server_args = None
        self.request_logger = SimpleNamespace(log_requests=False)
        self.requests = []

    async def generate_request(self, obj, request):
        self.requests.append(obj)
        num_tokens = len(obj.input_ids)
        output = self.model(
            torch.tensor(obj.input_ids),
            torch.arange(num_tokens),
            _prefill_batch([num_tokens]),
        )
        yield {
            "embedding": output.embeddings[0].tolist(),
            "meta_info": {"prompt_tokens": num_tokens},
        }


class TestServingClassifyBeamTokenClassifier(CustomTestCase):
    def test_returns_independent_sigmoid_probabilities_for_every_token(self):
        self.enterContext(
            get_context().override_server_args(model_path="dummy", device="cpu")
        )
        self.enterContext(patch("sglang.srt.models.beam.BeamModel", _TinyBackbone))
        num_labels, vocab_size = 28, 8
        id2label = {
            index: f"{side}/category_{index % 14}"
            for index, side in enumerate(["request"] * 14 + ["response"] * 14)
        }
        config = BeamConfig(
            vocab_size=vocab_size,
            hidden_size=num_labels,
            num_hidden_layers=2,
            num_attention_heads=2,
            num_key_value_heads=1,
            head_dim=4,
            layer_types=["sliding_attention", "full_attention"],
            mlp_layer_types=["dense", "dense"],
            architectures=["BeamForTokenClassification"],
            problem_type="multi_label_classification",
            id2label=id2label,
        )
        model = BeamForTokenClassification(config).eval()
        logits_table = 3 * torch.randn(
            vocab_size, num_labels, generator=torch.Generator().manual_seed(0)
        )
        with torch.no_grad():
            model.model.embed_tokens.weight.copy_(logits_table)
            model.score.weight.copy_(torch.eye(num_labels))
            model.score.bias.zero_()
        tokenizer_manager = _BeamTokenizerManager(model, config)
        serving = OpenAIServingClassify(tokenizer_manager, None)

        token_ids = [5, 0, 7, 5]
        response = asyncio.run(
            serving.handle_request(
                ClassifyRequest(model="reflection/Iris-Content-Guard", input=token_ids),
                None,
            )
        )

        self.assertEqual(tokenizer_manager.requests[0].input_ids, token_ids)
        (item,) = response.data
        logits = logits_table[token_ids]
        torch.testing.assert_close(
            torch.tensor(item.probs), torch.sigmoid(logits), rtol=0, atol=0
        )
        self.assertEqual(
            item.label, [id2label[i] for i in logits.argmax(dim=-1).tolist()]
        )
        self.assertEqual(item.num_classes, num_labels)
        self.assertEqual(response.usage.prompt_tokens, len(token_ids))


if __name__ == "__main__":
    unittest.main()
