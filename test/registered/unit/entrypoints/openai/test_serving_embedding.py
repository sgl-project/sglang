"""
Unit tests for the OpenAIServingEmbedding class from serving_embedding.py.
"""

import base64
import importlib
import importlib.abc
import importlib.machinery
import struct
import sys
import types
import unittest
import uuid
from unittest.mock import MagicMock, Mock

import jinja2
import torch


# Stub out sgl_kernel (and all submodules) before any sglang import so
# the test runs on CPU-only runners without the real CUDA library.
class _SglKernelMockLoader(importlib.abc.Loader):
    def create_module(self, spec):
        mod = types.ModuleType(spec.name)
        mod.__path__ = []
        mod.__package__ = spec.name
        mod.__loader__ = self
        mod.__getattr__ = lambda name: MagicMock()
        return mod

    def exec_module(self, module):
        pass


class _SglKernelMockFinder(importlib.abc.MetaPathFinder):
    """Import hook that intercepts all sgl_kernel.* imports and returns mocks."""

    _PREFIX = "sgl_kernel"
    _loader = _SglKernelMockLoader()

    def find_spec(self, fullname, path, target=None):
        if fullname == self._PREFIX or fullname.startswith(self._PREFIX + "."):
            return importlib.machinery.ModuleSpec(
                fullname, self._loader, is_package=True
            )
        return None


if "sgl_kernel" not in sys.modules:
    sys.meta_path.insert(0, _SglKernelMockFinder())

from fastapi import Request

from sglang.srt.entrypoints.openai.protocol import (
    EmbeddingRequest,
    MultimodalEmbeddingInput,
)
from sglang.srt.entrypoints.openai.serving_embedding import OpenAIServingEmbedding
from sglang.srt.managers.io_struct import EmbeddingReqInput
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, suite="base-a-test-cpu")
register_cpu_ci(est_time=6, suite="extra-test-cpu-intel")


# Mock TokenizerManager for embedding tests
class _MockTokenizerManager:
    def __init__(self):
        self.model_config = Mock()
        self.model_config.is_multimodal = False
        self.server_args = Mock()
        self.server_args.enable_cache_report = False
        self.model_path = "test-model"

        # Mock tokenizer
        self.tokenizer = Mock()
        self.tokenizer.encode = Mock(return_value=[1, 2, 3, 4, 5])
        self.tokenizer.decode = Mock(return_value="Test embedding input")
        self.tokenizer.chat_template = None
        self.tokenizer.bos_token_id = 1

        # Mock generate_request method for embeddings
        async def mock_generate_embedding():
            yield {
                "embedding": [0.1, 0.2, 0.3, 0.4, 0.5] * 20,  # 100-dim embedding
                "meta_info": {
                    "id": f"embd-{uuid.uuid4()}",
                    "prompt_tokens": 5,
                },
            }

        self.generate_request = Mock(return_value=mock_generate_embedding())


# Mock TemplateManager for embedding tests
class _MockTemplateManager:
    def __init__(self):
        self.chat_template_name = None  # None for embeddings usually
        self.jinja_template_content_format = "openai"
        self.completion_template_name = None
        self.jinja_template_may_reorder_tool_results = False


class ServingEmbeddingTestCase(unittest.TestCase):
    def setUp(self):
        """Set up test fixtures."""
        self.tokenizer_manager = _MockTokenizerManager()
        self.template_manager = _MockTemplateManager()
        self.serving_embedding = OpenAIServingEmbedding(
            self.tokenizer_manager, self.template_manager
        )

        self.request = Mock(spec=Request)
        self.request.headers = {}

        self.basic_req = EmbeddingRequest(
            model="test-model",
            input="Hello, how are you?",
            encoding_format="float",
        )
        self.list_req = EmbeddingRequest(
            model="test-model",
            input=["Hello, how are you?", "I am fine, thank you!"],
            encoding_format="float",
        )
        self.multimodal_req = EmbeddingRequest(
            model="test-model",
            input=[
                MultimodalEmbeddingInput(text="Hello", image="base64_image_data"),
                MultimodalEmbeddingInput(text="World", image=None),
            ],
            encoding_format="float",
        )
        self.image_only_multimodal_req = EmbeddingRequest(
            model="test-model",
            input=[
                MultimodalEmbeddingInput(text=None, image="base64_image_data"),
            ],
            encoding_format="float",
        )
        self.video_multimodal_req = EmbeddingRequest(
            model="test-model",
            input=[
                MultimodalEmbeddingInput(
                    text="Describe", image=None, video="base64_video_data"
                ),
            ],
            encoding_format="float",
        )
        self.token_ids_req = EmbeddingRequest(
            model="test-model",
            input=[1, 2, 3, 4, 5],
            encoding_format="float",
        )

    def test_convert_single_string_request(self):
        """Test converting single string request to internal format."""
        adapted_request, processed_request = (
            self.serving_embedding._convert_to_internal_request(self.basic_req)
        )

        self.assertIsInstance(adapted_request, EmbeddingReqInput)
        self.assertEqual(adapted_request.text, "Hello, how are you?")
        # self.assertEqual(adapted_request.rid, "test-id")
        self.assertEqual(processed_request, self.basic_req)

    def test_convert_list_string_request(self):
        """Test converting list of strings request to internal format."""
        adapted_request, processed_request = (
            self.serving_embedding._convert_to_internal_request(self.list_req)
        )

        self.assertIsInstance(adapted_request, EmbeddingReqInput)
        self.assertEqual(
            adapted_request.text, ["Hello, how are you?", "I am fine, thank you!"]
        )
        # self.assertEqual(adapted_request.rid, "test-id")
        self.assertEqual(processed_request, self.list_req)

    def test_convert_token_ids_request(self):
        """Test converting token IDs request to internal format."""
        adapted_request, processed_request = (
            self.serving_embedding._convert_to_internal_request(self.token_ids_req)
        )

        self.assertIsInstance(adapted_request, EmbeddingReqInput)
        self.assertEqual(adapted_request.input_ids, [1, 2, 3, 4, 5])
        # self.assertEqual(adapted_request.rid, "test-id")
        self.assertEqual(processed_request, self.token_ids_req)

    def test_single_embedding_input_uses_one_row_of_overrides(self):
        """Single inputs and equivalent one-item batches use the same vectors."""
        for prompt, count in (
            ([1, 1], 2),
            ("placeholder", 1),
            ([MultimodalEmbeddingInput(text="placeholder", image="image")], 1),
            ([[1, 1]], 2),
        ):
            vectors = [[1.0, 0.0], [0.0, 1.0]][:count]
            with self.subTest(prompt=prompt):
                request = EmbeddingRequest(
                    model="test-model",
                    input=prompt,
                    embed_override_token_id=1,
                    embed_overrides=[vectors],
                )
                adapted, _ = self.serving_embedding._convert_to_internal_request(
                    request
                )
                adapted.normalize_batch_and_arguments()
                single = adapted if adapted.is_single else adapted[0]
                self.assertEqual(len(single.embed_overrides), count)
                for vector, expected in zip(single.embed_overrides, vectors):
                    self.assertIsInstance(vector, torch.Tensor)
                    self.assertEqual(vector.ndim, 1)
                    self.assertEqual(vector.tolist(), expected)

    def test_single_embedding_preserves_missing_override_row(self):
        request = EmbeddingRequest(
            input="placeholder",
            embed_override_token_id=1,
            embed_overrides=[None],
        )
        adapted, _ = self.serving_embedding._convert_to_internal_request(request)
        self.assertIsNone(adapted.embed_overrides)

    def test_single_embedding_empty_override_row_means_no_overrides(self):
        """A single input's empty row [[]] carries zero overrides, not one empty vector.

        None is the only no-override form the tokenizer manager accepts.
        """
        for prompt in (
            [5, 6],
            "no placeholder",
            [MultimodalEmbeddingInput(text="no placeholder", image="image")],
        ):
            with self.subTest(prompt=prompt):
                request = EmbeddingRequest(
                    model="test-model",
                    input=prompt,
                    embed_override_token_id=1,
                    embed_overrides=[[]],
                )
                adapted, _ = self.serving_embedding._convert_to_internal_request(
                    request
                )
                adapted.normalize_batch_and_arguments()
                self.assertTrue(adapted.is_single)
                self.assertIsNone(adapted.embed_overrides)

    def test_single_embedding_input_rejects_multiple_override_rows(self):
        """A single input takes one override row, even when the first row is empty."""
        for overrides in ([[[1.0, 0.0]], [[0.0, 1.0]]], [[], [[1.0, 0.0]]]):
            with self.subTest(overrides=overrides):
                request = EmbeddingRequest(
                    model="test-model",
                    input=[1, 1],
                    embed_override_token_id=1,
                    embed_overrides=overrides,
                )
                with self.assertRaisesRegex(
                    ValueError, "exactly one embed_overrides entry, got 2"
                ):
                    self.serving_embedding._convert_to_internal_request(request)

    def test_embedding_batch_preserves_missing_override_rows(self):
        request = EmbeddingRequest(
            model="test-model",
            input=[[1], [2]],
            embed_override_token_id=1,
            embed_overrides=[[[1.0, 0.0]], None],
        )
        adapted, _ = self.serving_embedding._convert_to_internal_request(request)
        adapted.normalize_batch_and_arguments()
        self.assertEqual(adapted[0].embed_overrides[0].tolist(), [1.0, 0.0])
        self.assertIsNone(adapted[1].embed_overrides)

    def _batch_override_rows(self, prompt, overrides):
        request = EmbeddingRequest(
            model="test-model",
            input=prompt,
            embed_override_token_id=1,
            embed_overrides=overrides,
        )
        adapted, _ = self.serving_embedding._convert_to_internal_request(request)
        adapted.normalize_batch_and_arguments()
        self.assertFalse(adapted.is_single)
        rows = []
        for i in range(adapted.batch_size):
            row = adapted[i].embed_overrides
            for vector in row or []:
                self.assertIsInstance(vector, torch.Tensor)
                self.assertEqual(vector.ndim, 1)
            rows.append(None if row is None else [v.tolist() for v in row])
        return rows

    def test_one_item_embedding_batch_empty_override_row_means_no_overrides(self):
        """A one-item batch's empty row [[]] carries zero overrides, not one empty vector."""
        for prompt in ([[5, 6]], ["no placeholder"]):
            with self.subTest(prompt=prompt):
                self.assertEqual(self._batch_override_rows(prompt, [[]]), [None])

    def test_embedding_batch_empty_later_row_means_no_overrides(self):
        """An empty row after a non-empty one gives that input no overrides."""
        rows = self._batch_override_rows([[1], [6]], [[[1.0, 0.0]], []])
        self.assertEqual(rows, [[[1.0, 0.0]], None])

    def test_embedding_batch_empty_first_row_keeps_one_row_per_input(self):
        """An empty first row must not make the batch's rows read as one input's vectors."""
        for overrides, expected in (
            ([[], [[1.0, 0.0]]], [None, [[1.0, 0.0]]]),
            ([[], []], [None, None]),
        ):
            with self.subTest(overrides=overrides):
                rows = self._batch_override_rows([[6], [1]], overrides)
                self.assertEqual(rows, expected)

    def _assert_overrides_rejected(self, prompt, overrides, message):
        request = EmbeddingRequest(
            model="test-model",
            input=prompt,
            embed_override_token_id=1,
            embed_overrides=overrides,
        )
        with self.assertRaisesRegex(ValueError, message):
            self.serving_embedding._convert_to_internal_request(request)

    def test_single_embedding_rejects_empty_override_list(self):
        """embed_overrides=[] for a single input is a 400 naming the row count."""
        self._assert_overrides_rejected(
            [6], [], "A single input requires exactly one embed_overrides entry, got 0"
        )

    def test_single_embedding_rejects_ragged_override_vectors(self):
        """Vectors of different lengths in one row are a 400, not a tensor stack error."""
        self._assert_overrides_rejected(
            [1, 1],
            [[[1.0, 0.0], [1.0]]],
            r"embed_overrides\[0\] vectors must all have the same length",
        )

    def test_embedding_batch_rejects_surplus_override_rows(self):
        """A batch with more override rows than inputs is a 400, not silently truncated."""
        two_mm = [
            MultimodalEmbeddingInput(text="a", image="image"),
            MultimodalEmbeddingInput(text="b", image=None),
        ]
        for prompt, overrides, count in (
            ([[1]], [[], [[1.0, 0.0]]], (1, 2)),
            (["a", "b"], [None, None, None], (2, 3)),
            ([[1], [6]], [None, None, None], (2, 3)),
            (two_mm, [None, None, None], (2, 3)),
        ):
            with self.subTest(prompt=prompt):
                self._assert_overrides_rejected(
                    prompt,
                    overrides,
                    rf"one embed_overrides entry per input \({count[0]}\), "
                    rf"got {count[1]}",
                )

    def test_embedding_batch_rejects_missing_override_rows(self):
        """A batch with fewer override rows than inputs is a 400, not an IndexError."""
        two_mm = [
            MultimodalEmbeddingInput(text="a", image="image"),
            MultimodalEmbeddingInput(text="b", image=None),
        ]
        for prompt in ([[1], [6]], ["a", "b"], two_mm):
            with self.subTest(prompt=prompt):
                self._assert_overrides_rejected(
                    prompt,
                    [None],
                    r"one embed_overrides entry per input \(2\), got 1",
                )

    def test_convert_multimodal_request(self):
        """Test converting multimodal request to internal format."""
        adapted_request, processed_request = (
            self.serving_embedding._convert_to_internal_request(self.multimodal_req)
        )

        self.assertIsInstance(adapted_request, EmbeddingReqInput)
        # Should extract text and images separately
        self.assertEqual(len(adapted_request.text), 2)
        self.assertIn("Hello", adapted_request.text)
        self.assertIn("World", adapted_request.text)
        self.assertEqual(adapted_request.image_data[0], "base64_image_data")
        self.assertIsNone(adapted_request.image_data[1])
        # self.assertEqual(adapted_request.rid, "test-id")

    def test_convert_multimodal_request_with_jinja_chat_template(self):
        """Multimodal embeddings should apply explicit/HF Jinja chat templates."""
        self.tokenizer_manager.tokenizer.chat_template = "mock-template"
        self.tokenizer_manager.tokenizer.apply_chat_template = Mock(
            side_effect=[
                "<prompt>Hello<image></prompt>",
                "<prompt>World</prompt>",
            ]
        )

        adapted_request, _ = self.serving_embedding._convert_to_internal_request(
            self.multimodal_req
        )

        self.assertEqual(
            adapted_request.text,
            ["<prompt>Hello<image></prompt>", "<prompt>World</prompt>"],
        )
        self.assertEqual(adapted_request.image_data[0], "base64_image_data")
        self.assertIsNone(adapted_request.image_data[1])
        self.assertEqual(
            self.tokenizer_manager.tokenizer.apply_chat_template.call_count, 2
        )
        first_call = (
            self.tokenizer_manager.tokenizer.apply_chat_template.call_args_list[0]
        )
        first_messages = first_call.args[0]
        self.assertEqual(first_messages[0]["role"], "user")
        self.assertEqual(first_messages[0]["content"][0]["type"], "image")
        self.assertEqual(first_messages[0]["content"][1]["type"], "text")
        self.assertEqual(first_messages[0]["content"][1]["text"], "Hello")
        self.assertEqual(first_call.kwargs["tokenize"], False)
        self.assertEqual(first_call.kwargs["add_generation_prompt"], True)

        second_call = (
            self.tokenizer_manager.tokenizer.apply_chat_template.call_args_list[1]
        )
        second_messages = second_call.args[0]
        self.assertEqual(len(second_messages[0]["content"]), 1)
        self.assertEqual(second_messages[0]["content"][0]["type"], "text")
        self.assertEqual(second_messages[0]["content"][0]["text"], "World")

    def test_convert_image_only_multimodal_request_with_jinja_chat_template(self):
        """Image-only requests should not inject literal padding into Jinja prompts."""
        self.tokenizer_manager.tokenizer.chat_template = "mock-template"
        self.tokenizer_manager.tokenizer.apply_chat_template = Mock(
            return_value="<prompt><image></prompt>"
        )

        adapted_request, _ = self.serving_embedding._convert_to_internal_request(
            self.image_only_multimodal_req
        )

        self.assertEqual(adapted_request.text, "<prompt><image></prompt>")
        first_call = self.tokenizer_manager.tokenizer.apply_chat_template.call_args
        first_messages = first_call.args[0]
        self.assertEqual(first_messages[0]["role"], "user")
        self.assertEqual(len(first_messages[0]["content"]), 1)
        self.assertEqual(first_messages[0]["content"][0]["type"], "image")

    def test_convert_video_multimodal_request_with_jinja_chat_template(self):
        """Video inputs should land in video_data and flow through the Jinja branch."""
        self.tokenizer_manager.tokenizer.chat_template = "mock-template"
        self.tokenizer_manager.tokenizer.apply_chat_template = Mock(
            return_value="<prompt>Describe<video></prompt>"
        )

        adapted_request, _ = self.serving_embedding._convert_to_internal_request(
            self.video_multimodal_req
        )

        self.assertEqual(adapted_request.text, "<prompt>Describe<video></prompt>")
        self.assertEqual(adapted_request.video_data, "base64_video_data")
        self.assertIsNone(adapted_request.image_data)
        first_messages = (
            self.tokenizer_manager.tokenizer.apply_chat_template.call_args.args[0]
        )
        content = first_messages[0]["content"]
        self.assertEqual([c["type"] for c in content], ["video", "text"])

    def test_multimodal_request_falls_back_when_no_chat_template(self):
        """Without any chat template the raw-text fallback must run without raising."""
        self.tokenizer_manager.tokenizer.chat_template = None

        adapted_request, _ = self.serving_embedding._convert_to_internal_request(
            self.image_only_multimodal_req
        )

        # text=None on an image-only input falls back to the "padding" literal.
        self.assertEqual(adapted_request.text, "padding")
        self.assertEqual(adapted_request.image_data, "base64_image_data")

    def test_multimodal_request_with_no_tokenizer_uses_fallback(self):
        """Missing tokenizer should not crash the Jinja branch check."""
        self.tokenizer_manager.tokenizer = None

        adapted_request, _ = self.serving_embedding._convert_to_internal_request(
            self.multimodal_req
        )

        self.assertEqual(adapted_request.text, ["Hello", "World"])

    def test_jinja_template_errors_are_raised_as_value_error(self):
        """Template failures should be converted to ValueError for a 400 response."""
        self.tokenizer_manager.tokenizer.chat_template = "mock-template"
        self.tokenizer_manager.tokenizer.apply_chat_template = Mock(
            side_effect=jinja2.TemplateError("bad template")
        )

        with self.assertRaisesRegex(ValueError, "bad template"):
            self.serving_embedding._convert_to_internal_request(
                self.image_only_multimodal_req
            )

    def test_jinja_template_syntax_error_includes_location(self):
        """TemplateSyntaxError should surface template name and line number."""
        err = jinja2.TemplateSyntaxError("unexpected end", lineno=7, name="mock.jinja")
        self.tokenizer_manager.tokenizer.chat_template = "mock-template"
        self.tokenizer_manager.tokenizer.apply_chat_template = Mock(side_effect=err)

        with self.assertRaises(ValueError) as ctx:
            self.serving_embedding._convert_to_internal_request(
                self.image_only_multimodal_req
            )
        message = str(ctx.exception)
        self.assertIn("mock.jinja", message)
        self.assertIn("line=7", message)

    def test_non_jinja_template_errors_are_raised_as_value_error(self):
        """TypeError / KeyError from apply_chat_template should map to 400, not 500."""
        self.tokenizer_manager.tokenizer.chat_template = "mock-template"
        self.tokenizer_manager.tokenizer.apply_chat_template = Mock(
            side_effect=KeyError("missing_field")
        )

        with self.assertRaisesRegex(ValueError, "missing_field"):
            self.serving_embedding._convert_to_internal_request(
                self.image_only_multimodal_req
            )

    def test_base64_embedding_response_uses_little_endian_float32(self):
        response = self.serving_embedding._build_embedding_response(
            [{"embedding": [0.25, -1.5], "meta_info": {"prompt_tokens": 2}}],
            encoding_format="base64",
        )

        encoded_embedding = response.data[0].embedding
        self.assertIsInstance(encoded_embedding, str)
        self.assertEqual(
            struct.unpack("<2f", base64.b64decode(encoded_embedding)), (0.25, -1.5)
        )
        self.assertEqual(response.usage.prompt_tokens, 2)

    def test_rejects_unknown_embedding_encoding_format(self):
        invalid_request = EmbeddingRequest(
            model="test-model", input="hello", encoding_format="binary"
        )

        self.assertIn(
            "encoding_format must be either",
            self.serving_embedding._validate_request(invalid_request),
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
