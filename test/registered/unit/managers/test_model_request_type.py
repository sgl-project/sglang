import unittest
from types import SimpleNamespace
from unittest.mock import Mock

from sglang.srt.managers.io_struct import EmbeddingReqInput, GenerateReqInput
from sglang.srt.managers.tokenizer_manager import TokenizerManager
from sglang.srt.runtime_context import get_context
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class TestModelRequestType(CustomTestCase):
    def setUp(self):
        override = get_context().override_server_args()
        override.install()
        self.addCleanup(override.restore)
        self.manager = TokenizerManager.__new__(TokenizerManager)
        self.manager.is_generation = False
        self.manager.is_single_token_read = False
        self.manager.max_req_len = 128
        self.manager.max_req_input_len = 122
        self.manager.num_reserved_tokens = 0
        self.manager.allow_auto_truncate = False
        self.manager.validate_total_tokens = False
        self.manager.model_config = SimpleNamespace(
            joint_head_config=None, pointer_head=None
        )
        self.manager._validate_for_matryoshka_dim = Mock()

    def validate(self, request):
        self.manager._validate_one_request(request, request.input_ids)

    def test_pooling_model_rejects_generation_before_dispatch(self):
        for stream in (False, True):
            for max_new_tokens in (0, 1, 16):
                with self.subTest(stream=stream, max_new_tokens=max_new_tokens):
                    request = GenerateReqInput(
                        input_ids=[2] + [1000] * 18,
                        stream=stream,
                        sampling_params={"max_new_tokens": max_new_tokens},
                    )
                    with self.assertRaisesRegex(
                        ValueError, "does not support text generation.* /encode"
                    ):
                        self.validate(request)

    def test_pooling_model_rejects_batched_generation(self):
        request = GenerateReqInput(
            input_ids=[[2, 1000], [2, 1001, 1002]],
            sampling_params={"max_new_tokens": 16, "n": 2},
        )
        request.normalize_batch_and_arguments()
        for index in range(request.batch_size):
            with self.subTest(index=index):
                with self.assertRaisesRegex(ValueError, "/v1/embeddings"):
                    self.validate(request[index])

    def test_pooling_model_rejects_generation_with_input_embeds(self):
        request = GenerateReqInput(
            input_embeds=[[0.0, 1.0]] * 19,
            sampling_params={"max_new_tokens": 1},
        )
        with self.assertRaisesRegex(ValueError, "does not support text generation"):
            self.validate(request)

    def test_invalid_generation_is_rejected_before_truncation(self):
        self.manager.allow_auto_truncate = True
        request = GenerateReqInput(
            input_ids=[1000] * 200, sampling_params={"max_new_tokens": 16}
        )
        with self.assertRaisesRegex(ValueError, "does not support text generation"):
            self.validate(request)
        self.assertEqual(len(request.input_ids), 200)

    def test_pooling_model_accepts_embedding(self):
        request = EmbeddingReqInput(input_ids=[2] + [1000] * 18, sampling_params={})
        self.validate(request)
        self.manager._validate_for_matryoshka_dim.assert_called_once_with(request)

    def test_generation_model_accepts_generation(self):
        self.manager.is_generation = True
        self.validate(
            GenerateReqInput(
                input_ids=[2] + [1000] * 18,
                sampling_params={"max_new_tokens": 16},
            )
        )

    def test_generation_model_still_rejects_embedding(self):
        self.manager.is_generation = True
        with self.assertRaisesRegex(ValueError, "does not appear to be an embedding"):
            self.validate(EmbeddingReqInput(input_ids=[2, 1000], sampling_params={}))


if __name__ == "__main__":
    unittest.main()
