import asyncio
import unittest
from types import SimpleNamespace

import torch
from transformers import LlamaConfig, Qwen2Config

from sglang.srt.configs.embedding_model_spec import resolve_embedding_model_spec
from sglang.srt.entrypoints.openai.protocol import ClassifyRequest
from sglang.srt.entrypoints.openai.serving_classify import OpenAIServingClassify
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


def _classify(*, hf_config, scores):
    """Return the /v1/classify results for a batch of raw head outputs."""

    async def generate_request(obj, request):
        yield [{"embedding": row, "meta_info": {"prompt_tokens": 1}} for row in scores]

    tokenizer_manager = SimpleNamespace(
        model_config=SimpleNamespace(
            hf_config=hf_config,
            embedding_model_spec=resolve_embedding_model_spec(
                hf_config.architectures,
                is_embedding_requested=True,
                is_embedding_gemma=False,
            ),
        ),
        served_model_name="classifier",
        model_path="classifier",
        server_args=None,
        request_logger=SimpleNamespace(log_requests=False),
        generate_request=generate_request,
    )
    serving = OpenAIServingClassify(tokenizer_manager, None)
    response = asyncio.run(
        serving.handle_request(ClassifyRequest(input=["text"] * len(scores)), None)
    )
    return response.data


class TestServingClassifyScores(CustomTestCase):
    def test_single_output_heads_return_sigmoid_of_the_score(self):
        """Inputs with different scores must not all get probs [1.0]."""
        configs = {
            "classifier": LlamaConfig(
                architectures=["LlamaForSequenceClassification"], num_labels=1
            ),
            # The head has one output, but the config keeps the default two labels.
            "reward": Qwen2Config(architectures=["Qwen2ForRewardModel"]),
        }
        scores = [[4.25], [-3.5], [0.0]]
        for name, hf_config in configs.items():
            with self.subTest(name):
                data = _classify(hf_config=hf_config, scores=scores)
                torch.testing.assert_close(
                    torch.tensor([item.probs for item in data]),
                    torch.tensor([[0.985936], [0.029312], [0.5]]),
                )
                self.assertEqual({item.label for item in data}, {"LABEL_0"})

    def test_regression_heads_return_raw_scores(self):
        """Regression outputs must keep their values and signs."""
        for row in ([-3.5], [1.5, -2.0, 0.25]):
            with self.subTest(num_targets=len(row)):
                hf_config = LlamaConfig(
                    architectures=["LlamaForSequenceClassification"],
                    num_labels=len(row),
                    problem_type="regression",
                )
                (item,) = _classify(hf_config=hf_config, scores=[row])
                self.assertEqual(item.probs, row)


if __name__ == "__main__":
    unittest.main()
