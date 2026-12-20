import asyncio
import unittest
from types import SimpleNamespace

from sglang.srt.configs.embedding_model_spec import EmbeddingTask
from sglang.srt.entrypoints.openai.protocol import ClassifyRequest
from sglang.srt.entrypoints.openai.serving_classify import OpenAIServingClassify
from sglang.srt.utils.json_response import ORJSONResponse
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


def _classify(scores, *, per_token=False, multi_label=False):
    async def generate_request(obj, request):
        yield {"embedding": scores, "meta_info": {"prompt_tokens": 2}}

    config = SimpleNamespace(
        id2label={0: "left", 1: "right"},
        problem_type="multi_label_classification" if multi_label else None,
    )
    task = EmbeddingTask.TOKEN_CLASSIFY if per_token else EmbeddingTask.CLASSIFY
    manager = SimpleNamespace(
        model_config=SimpleNamespace(
            hf_config=config, embedding_model_spec=SimpleNamespace(task=task)
        ),
        served_model_name="test",
        server_args=None,
        request_logger=SimpleNamespace(log_requests=False),
        generate_request=generate_request,
    )
    serving = OpenAIServingClassify(manager, None)
    return asyncio.run(serving.handle_request(ClassifyRequest(input=[1, 2]), None))


class TestClassifyProbabilities(CustomTestCase):
    def test_undefined_softmax_is_a_server_error(self):
        for scores in ([0.0, float("nan")], [float("inf"), 1.0], [-float("inf")] * 2):
            with self.subTest(scores=scores):
                response = _classify(scores)
                self.assertIsInstance(response, ORJSONResponse)
                self.assertEqual(response.status_code, 500)
                self.assertIn(b"non-finite", response.body)

    def test_nan_in_later_token_is_a_server_error(self):
        response = _classify(
            [[1.0, 0.0], [0.0, float("nan")]], per_token=True, multi_label=True
        )
        self.assertIsInstance(response, ORJSONResponse)
        self.assertEqual(response.status_code, 500)
        self.assertIn(b"non-finite", response.body)

    def test_infinite_logits_with_defined_probabilities(self):
        item = _classify([-float("inf"), 0.0]).data[0]
        self.assertEqual(item.probs, [0.0, 1.0])
        self.assertEqual(item.label, "right")
        item = _classify([float("inf"), -float("inf")], multi_label=True).data[0]
        self.assertEqual(item.probs, [1.0, 0.0])
        self.assertEqual(item.label, "left")


if __name__ == "__main__":
    unittest.main()
