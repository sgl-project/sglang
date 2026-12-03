"""
Unit-tests for the refactored completions-serving handler (no pytest).
Run with:
    python -m unittest tests.test_serving_completions_unit -v
"""

from sglang.test.test_utils import maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()  # must precede any import that pulls in sgl_kernel

import json
import unittest
from http import HTTPStatus
from typing import Optional
from unittest.mock import AsyncMock, Mock, patch

from fastapi import Request

from sglang.srt.entrypoints.openai.protocol import (
    CompletionRequest,
    SpecTokensDetails,
)
from sglang.srt.entrypoints.openai.serving_completions import OpenAIServingCompletion
from sglang.srt.managers.tokenizer_manager import TokenizerManager
from sglang.srt.runtime_context import get_context, publish, reset_context
from sglang.srt.server_args import ServerArgs
from sglang.srt.utils import get_or_create_event_loop
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


def _spec_result(index):
    return {
        "text": f"choice-{index}",
        "meta_info": {
            "id": "cmpl-spec-test",
            "prompt_tokens": 10,
            "completion_tokens": 2,
            "cached_tokens": 0,
            "finish_reason": {"type": "stop"},
            "weight_version": "default",
            "spec_accept_rate": 0.5,
            "spec_accept_length": 2.0,
            "spec_cap_length": index + 1.0,
            "spec_block_accept_length": index + 0.5,
            "spec_num_correct_drafts": 1,
            "spec_num_proposed_drafts": 2,
            "spec_verify_ct": 1,
            "spec_correct_drafts_histogram": [0, 1],
            "spec_cap_lens_histogram": [index, 1],
        },
        "index": index,
    }


def _plain_result(index):
    return {
        "text": f"choice-{index}",
        "meta_info": {
            "id": "cmpl-spec-test",
            "prompt_tokens": 10,
            "completion_tokens": 1,
            "cached_tokens": 0,
            "cached_tokens_details": {"device": 2},
            "finish_reason": {"type": "stop"},
            "weight_version": "default",
        },
        "index": index,
    }


class _MockTemplateManager:
    """Minimal mock for TemplateManager."""

    def __init__(self):
        self.chat_template_name: Optional[str] = None
        self.jinja_template_content_format: Optional[str] = None
        self.completion_template_name: Optional[str] = (
            None  # Set to None to avoid template processing
        )
        self.jinja_template_may_reorder_tool_results = False


class ServingCompletionTestCase(unittest.TestCase):
    """Bundle all prompt/echo tests in one TestCase."""

    # ---------- shared test fixtures ----------
    def setUp(self):
        reset_context()
        self.addCleanup(reset_context)
        publish(ServerArgs(model_path="dummy"), role="tokenizer")
        # build the mock TokenizerManager once for every test
        tm = Mock(spec=TokenizerManager)

        tm.tokenizer = Mock()
        tm.tokenizer.encode.return_value = [1, 2, 3, 4]
        tm.tokenizer.decode.return_value = "decoded text"
        tm.tokenizer.bos_token_id = 1

        tm.model_config = Mock(is_multimodal=False, vocab_size=32000)
        tm.server_args = Mock(enable_cache_report=False)

        tm.generate_request = AsyncMock()
        tm.create_abort_task = Mock()

        self.template_manager = _MockTemplateManager()
        self.sc = OpenAIServingCompletion(tm, self.template_manager)
        self.fastapi_request = Mock(spec=Request)

    def test_validate_request_bounds_logprobs_to_vocab(self):
        """logprobs outside [0, vocab_size] must be a 400, not a topk that
        kills the scheduler."""
        for logprobs, ok in ((-1, False), (32001, False), (0, True), (32000, True)):
            with self.subTest(logprobs=logprobs):
                req = CompletionRequest(model="x", prompt="Hi", logprobs=logprobs)
                error = self.sc._validate_request(req)
                if ok:
                    self.assertIsNone(error)
                else:
                    self.assertEqual(
                        error, f"logprobs must be in [0, 32000], got {logprobs}."
                    )

    # ---------- prompt-handling ----------

    def test_cache_salt_and_extra_key_remain_distinct(self):
        req = CompletionRequest(
            model="x",
            prompt=[1, 2, 3, 4],
            max_tokens=1,
            cache_salt="tenant-a",
            extra_key="classification",
        )
        internal, _ = self.sc._convert_to_internal_request(req)
        self.assertEqual(internal.cache_salt, "tenant-a")
        self.assertEqual(internal.extra_key, "classification")

    def test_single_request_rejects_batched_cache_salt(self):
        req = CompletionRequest(
            model="x",
            prompt=[1, 2, 3, 4],
            max_tokens=1,
            cache_salt=["tenant-a"],
        )
        internal, _ = self.sc._convert_to_internal_request(req)
        with self.assertRaisesRegex(ValueError, "single request"):
            internal.normalize_batch_and_arguments()

    # ---------- echo-handling ----------

    # ---------- response_format handling ----------

    def test_response_format_json_schema_missing_schema(self):
        """Test that json_schema response_format without a schema raises a ValueError."""
        req = CompletionRequest(
            model="x",
            prompt="Generate a JSON object:",
            max_tokens=100,
            response_format={"type": "json_schema"},
        )
        with self.assertRaises(ValueError):
            self.sc._build_sampling_params(req)

    def test_streaming_abort_yields_error(self):
        """Test that an abort finish reason during streaming correctly yields an error and stops."""
        err_msg = "Aborted by scheduler"
        err_code = HTTPStatus.INTERNAL_SERVER_ERROR

        async def _mock_generate_abort(*args, **kwargs):
            yield {
                "text": "Partial ",
                "meta_info": {
                    "id": "cmpl-test",
                    "prompt_tokens": 10,
                    "completion_tokens": 2,
                    "cached_tokens": 0,
                    "finish_reason": {
                        "type": "abort",
                        "status_code": err_code,
                        "message": err_msg,
                    },
                    "output_token_logprobs": [],
                    "output_token_logprobs_length": 0,
                    "output_top_logprobs": [],
                },
                "index": 0,
            }

        self.sc.tokenizer_manager.generate_request = _mock_generate_abort

        req = CompletionRequest(
            model="x",
            prompt="Hello world",
            max_tokens=100,
            stream=True,
            logprobs=5,
        )

        adapted_request, _ = self.sc._convert_to_internal_request(req)

        async def run_stream():
            chunks = []
            try:
                async for chunk in self.sc._generate_completion_stream(
                    adapted_request, req, self.fastapi_request
                ):
                    chunks.append(chunk)
            except Exception as e:
                print(f"Error during stream iteration: {e}")
            return chunks

        loop = get_or_create_event_loop()
        chunks = loop.run_until_complete(run_stream())

        error_chunk_data = None
        for c in chunks:
            if "error" in c:
                error_chunk_data = json.loads(c[len("data: ") :])
                break
        self.assertIsNotNone(error_chunk_data, "Error chunk not found in stream")
        self.assertEqual(error_chunk_data["error"]["message"], err_msg)
        self.assertEqual(error_chunk_data["error"]["code"], err_code.value)

        # Ensure the stream stops after the abort error
        # The last chunk should be "data: [DONE]\n\n"
        self.assertEqual(chunks[-1], "data: [DONE]\n\n")

        # Check that there is an error chunk and a DONE chunk, and possibly a role chunk
        self.assertGreaterEqual(len(chunks), 2)
        self.assertIn("error", chunks[0])

    def test_echo_with_zero_logprobs_streaming(self):
        """logprobs=0 requests token logprobs without top-logprobs, so the
        scheduler never fills the top-logprob keys. The echo branch must not
        assume they are present."""

        async def _mock_generate(*args, **kwargs):
            yield {
                "text": "Hello world",
                "meta_info": {
                    "id": "cmpl-test",
                    "prompt_tokens": 2,
                    "completion_tokens": 2,
                    "cached_tokens": 0,
                    "finish_reason": {"type": "stop"},
                    # top_logprobs_num == 0, so no input/output top-logprob keys.
                    "input_token_logprobs": [],
                    "output_token_logprobs": [
                        (-0.1, 3, "Hello"),
                        (-0.2, 4, " world"),
                    ],
                    "output_token_logprobs_length": 2,
                },
                "index": 0,
            }

        self.sc.tokenizer_manager.generate_request = _mock_generate

        req = CompletionRequest(
            model="x",
            prompt="Hi",
            max_tokens=100,
            stream=True,
            echo=True,
            logprobs=0,
        )
        adapted_request, _ = self.sc._convert_to_internal_request(req)

        async def run_stream():
            return [
                chunk
                async for chunk in self.sc._generate_completion_stream(
                    adapted_request, req, self.fastapi_request
                )
            ]

        loop = get_or_create_event_loop()
        chunks = loop.run_until_complete(run_stream())

        # Assert on the payload, not just termination: a regression that
        # silently drops logprobs still produces a well-formed stream.
        self.assertNotIn("error", chunks[0])
        self.assertEqual(chunks[-1], "data: [DONE]\n\n")

        choice = json.loads(chunks[0][len("data: ") :])["choices"][0]
        self.assertTrue(choice["text"].startswith("Hi"))
        logprobs = choice["logprobs"]
        # logprobs=0 asks for token logprobs but no top-logprobs, and the echoed
        # prompt contributes none because input logprobs were never requested.
        self.assertEqual(logprobs["tokens"], ["Hello", " world"])
        self.assertEqual(logprobs["token_logprobs"], [-0.1, -0.2])
        self.assertEqual(logprobs["top_logprobs"], [])

    def test_echo_with_zero_logprobs_non_streaming(self):
        """Same contract on the non-streaming path."""
        req = CompletionRequest(
            model="x",
            prompt="Hi",
            max_tokens=100,
            echo=True,
            logprobs=0,
        )
        ret = [
            {
                "text": " world",
                "meta_info": {
                    "id": "cmpl-test",
                    "prompt_tokens": 2,
                    "completion_tokens": 1,
                    "cached_tokens": 0,
                    "finish_reason": {"type": "stop"},
                    "weight_version": "v1",
                    "input_token_logprobs": [],
                    "output_token_logprobs": [(-0.1, 3, " world")],
                    "output_token_logprobs_length": 1,
                },
            }
        ]

        response = self.sc._build_completion_response(req, ret, 1234567890)

        self.assertEqual(len(response.choices), 1)
        self.assertEqual(response.choices[0].logprobs.token_logprobs, [-0.1])
        self.assertEqual(response.choices[0].logprobs.top_logprobs, [])

    def test_streaming_token_ids_deltas_cover_output_exactly(self):
        req = CompletionRequest(
            model="x",
            prompt="Hi",
            max_tokens=10,
            stream=True,
            return_token_ids=True,
        )
        adapted_request, _ = self.sc._convert_to_internal_request(req)

        for incremental in (False, True):
            # Both of these are read through `get_serving()` now, so assigning
            # them on the mock manager's record has no effect on what the code
            # under test sees. State them where the code reads them.
            with (
                self.subTest(incremental_streaming_output=incremental),
                get_context().override_server_args(
                    stream_response_default_include_usage=False,
                    incremental_streaming_output=incremental,
                ),
            ):
                texts = ("a", "b", "c") if incremental else ("a", "ab", "abc")
                output_ids = (
                    ([5], [6], [7]) if incremental else ([5], [5, 6], [5, 6, 7])
                )
                chunks = [
                    {
                        "text": text,
                        "output_ids": ids,
                        "prompt_token_ids": [1, 2],
                        "meta_info": {
                            "id": "cmpl-test",
                            "prompt_tokens": 2,
                            "completion_tokens": i + 1,
                            "finish_reason": {"type": "stop"} if i == 2 else None,
                        },
                        "index": 0,
                    }
                    for i, (text, ids) in enumerate(zip(texts, output_ids))
                ]

                async def _mock_generate(*args, _chunks=chunks, **kwargs):
                    for chunk in _chunks:
                        yield chunk

                self.sc.tokenizer_manager.generate_request = _mock_generate

                async def run_stream():
                    return [
                        chunk
                        async for chunk in self.sc._generate_completion_stream(
                            adapted_request, req, self.fastapi_request
                        )
                    ]

                loop = get_or_create_event_loop()
                raw_chunks = loop.run_until_complete(run_stream())

                choices = []
                for raw in raw_chunks:
                    if not raw.startswith("data: ") or raw.strip() == "data: [DONE]":
                        continue
                    data = json.loads(raw[len("data: ") :])
                    choices.extend(data.get("choices", []))

                token_ids = [tid for c in choices for tid in c.get("token_ids", [])]
                text = "".join(c["text"] for c in choices)
                self.assertEqual(text, "abc")
                self.assertEqual(token_ids, [5, 6, 7])
                self.assertEqual(choices[0]["prompt_token_ids"], [1, 2])
                for choice in choices[1:]:
                    self.assertNotIn("prompt_token_ids", choice)

    def test_non_streaming_cached_tokens_details_emits_sglext(self):
        """Test that non-streaming completion responses emit cached token details in sglext."""

        req = CompletionRequest(
            model="x",
            prompt="Hello world",
            max_tokens=100,
            return_cached_tokens_details=True,
        )
        ret = [
            {
                "text": "Cached response",
                "meta_info": {
                    "id": "cmpl-cache-test",
                    "prompt_tokens": 10,
                    "completion_tokens": 2,
                    "cached_tokens": 6,
                    "cached_tokens_details": {
                        "device": 4,
                        "host": 1,
                        "storage": 1,
                        "storage_backend": "file",
                    },
                    "finish_reason": {"type": "stop", "matched": None},
                    "weight_version": "default",
                },
            }
        ]

        response = self.sc._build_completion_response(req, ret, 1234567890)

        self.assertIsNotNone(response.sglext)
        self.assertEqual(
            response.sglext.cached_tokens_details.model_dump(exclude_none=True),
            {
                "device": 4,
                "host": 1,
                "storage": 1,
                "storage_backend": "file",
            },
        )

    def test_parallel_sampling_returns_spec_details_per_choice(self):
        req = CompletionRequest(
            model="x",
            prompt="Hello world",
            max_tokens=100,
            n=2,
            return_spec_tokens_details=True,
        )
        ret = [_spec_result(index) for index in range(2)]

        response = self.sc._build_completion_response(req, ret, 1234567890)

        details = response.sglext.spec_tokens_details
        self.assertEqual(len(details), 2)
        self.assertEqual(details[0].spec_cap_length, 1.0)
        self.assertEqual(details[0].spec_block_accept_length, 0.5)
        self.assertEqual(details[0].spec_cap_lens_histogram, [0, 1])
        self.assertEqual(details[1].spec_cap_length, 2.0)
        self.assertEqual(details[1].spec_block_accept_length, 1.5)
        self.assertEqual(details[1].spec_cap_lens_histogram, [1, 1])

        single_req = req.model_copy(update={"n": 1})
        single_response = self.sc._build_completion_response(
            single_req, ret[:1], 1234567890
        )
        self.assertEqual(
            single_response.sglext.spec_tokens_details.spec_cap_length,
            1.0,
        )

        disabled_req = single_req.model_copy(
            update={"return_spec_tokens_details": False}
        )
        disabled_response = self.sc._build_completion_response(
            disabled_req, ret[:1], 1234567890
        )
        self.assertIsNone(disabled_response.sglext)

        # Batched prompts (strings or token IDs) with n=1 return one entry per choice.
        for prompt in (["Hello", "World"], [[1, 2], [3, 4]]):
            with self.subTest(batched_prompt=prompt):
                batch_req = single_req.model_copy(update={"prompt": prompt})
                batch_resp = self.sc._build_completion_response(
                    batch_req, ret, 1234567890
                )
                batch_details = batch_resp.sglext.spec_tokens_details
                self.assertIsInstance(batch_details, list)
                self.assertEqual(
                    [item.spec_cap_length for item in batch_details], [1.0, 2.0]
                )
                self.assertEqual(
                    [item.spec_cap_lens_histogram for item in batch_details],
                    [[0, 1], [1, 1]],
                )

        # Single-element prompt list still produces one choice -> single object.
        single_list_resp = self.sc._build_completion_response(
            single_req.model_copy(update={"prompt": ["Hello"]}), ret[:1], 1234567890
        )
        self.assertIsInstance(
            single_list_resp.sglext.spec_tokens_details, SpecTokensDetails
        )
        self.assertEqual(
            single_list_resp.sglext.spec_tokens_details.spec_cap_length, 1.0
        )

        # Partial spec stats keep choice.index alignment with zero-verify entries,
        # and all-plain responses omit spec_tokens_details (None, not []).
        batch_req = single_req.model_copy(update={"prompt": ["Hello", "World"]})
        for multi_req in (batch_req, req):
            for case, items, expected in (
                (
                    "choice0_missing",
                    [_plain_result(0), _spec_result(1)],
                    (SpecTokensDetails(), 2.0),
                ),
                (
                    "choice1_missing",
                    [_spec_result(0), _plain_result(1)],
                    (1.0, SpecTokensDetails()),
                ),
            ):
                with self.subTest(case=case, prompt=multi_req.prompt, n=multi_req.n):
                    partial_details = self.sc._build_completion_response(
                        multi_req, items, 1234567890
                    ).sglext.spec_tokens_details
                    self.assertIsInstance(partial_details, list)
                    self.assertEqual(len(partial_details), 2)
                    for idx, exp in enumerate(expected):
                        if isinstance(exp, SpecTokensDetails):
                            self.assertEqual(partial_details[idx], exp)
                        else:
                            self.assertEqual(partial_details[idx].spec_verify_ct, 1)
                            self.assertEqual(partial_details[idx].spec_cap_length, exp)

            with self.subTest(empty=True, prompt=multi_req.prompt, n=multi_req.n):
                empty_resp = self.sc._build_completion_response(
                    multi_req.model_copy(update={"return_cached_tokens_details": True}),
                    [_plain_result(0), _plain_result(1)],
                    1234567890,
                )
                self.assertIsNotNone(empty_resp.sglext)
                self.assertIsNone(empty_resp.sglext.spec_tokens_details)

    def test_streaming_parallel_sampling_orders_spec_details_by_choice(self):
        async def run_stream(request, mock_gen):
            self.sc.tokenizer_manager.generate_request = mock_gen
            adapted_request, _ = self.sc._convert_to_internal_request(request)
            chunks = [
                chunk
                async for chunk in self.sc._generate_completion_stream(
                    adapted_request, request, self.fastapi_request
                )
            ]
            parsed = [
                json.loads(chunk[len("data: ") :])
                for chunk in chunks
                if chunk.startswith("data: ") and chunk.strip() != "data: [DONE]"
            ]
            return next(chunk["sglext"] for chunk in parsed if "sglext" in chunk)

        def collect_sglext(request, mock_gen):
            return get_or_create_event_loop().run_until_complete(
                run_stream(request, mock_gen)
            )

        async def mock_generate(*args, **kwargs):
            for index in (1, 0):
                yield _spec_result(index)

        req = CompletionRequest(
            model="x",
            prompt="Hello world",
            max_tokens=100,
            n=2,
            stream=True,
            return_spec_tokens_details=True,
        )
        batch_req = req.model_copy(update={"prompt": ["Hello", "World"], "n": 1})
        token_batch_req = batch_req.model_copy(update={"prompt": [[1, 2], [3, 4]]})

        for multi_req in (req, batch_req):
            with self.subTest(ordered=True, prompt=multi_req.prompt, n=multi_req.n):
                details = collect_sglext(multi_req, mock_generate)[
                    "spec_tokens_details"
                ]
                self.assertEqual(
                    [item["spec_cap_length"] for item in details], [1.0, 2.0]
                )
                self.assertEqual(
                    [item["spec_cap_lens_histogram"] for item in details],
                    [[0, 1], [1, 1]],
                )

        async def mock_single_generate(*args, **kwargs):
            yield _spec_result(0)

        for single_prompt in ("Hello world", ["Hello"]):
            with self.subTest(single_prompt=single_prompt):
                single_req = req.model_copy(update={"prompt": single_prompt, "n": 1})
                single_details = collect_sglext(single_req, mock_single_generate)[
                    "spec_tokens_details"
                ]
                self.assertIsInstance(single_details, dict)
                self.assertEqual(single_details["spec_cap_length"], 1.0)

        # Partial stats, absent choices, and subsequent plain chunks keep alignment.
        zero_entry = SpecTokensDetails().model_dump()

        def make_stream(*items):
            async def _gen(*args, **kwargs):
                for item in items:
                    yield item

            return _gen

        stream_cases = (
            ("choice0_missing", (_spec_result(1), _plain_result(0)), (zero_entry, 2.0)),
            ("choice1_missing", (_plain_result(1), _spec_result(0)), (1.0, zero_entry)),
            ("choice0_absent", (_spec_result(1),), (zero_entry, 2.0)),
            ("choice1_absent", (_spec_result(0),), (1.0, zero_entry)),
            (
                "later_plain_preserves_spec",
                (_spec_result(0), _plain_result(0), _spec_result(1)),
                (1.0, 2.0),
            ),
        )
        for multi_req in (batch_req, token_batch_req, req):
            for case, items, expected in stream_cases:
                with self.subTest(case=case, prompt=multi_req.prompt, n=multi_req.n):
                    details = collect_sglext(multi_req, make_stream(*items))[
                        "spec_tokens_details"
                    ]
                    self.assertIsInstance(details, list)
                    self.assertEqual(len(details), 2)
                    for idx, exp in enumerate(expected):
                        if isinstance(exp, dict):
                            self.assertEqual(details[idx], exp)
                        else:
                            self.assertEqual(details[idx]["spec_verify_ct"], 1)
                            self.assertEqual(details[idx]["spec_cap_length"], exp)

        # All-plain multi-choice stream omits spec_tokens_details.
        all_plain = make_stream(_plain_result(0), _plain_result(1))
        for empty_req in (
            batch_req.model_copy(update={"return_cached_tokens_details": True}),
            req.model_copy(update={"return_cached_tokens_details": True}),
        ):
            with self.subTest(
                empty_stream=True, prompt=empty_req.prompt, n=empty_req.n
            ):
                self.assertNotIn(
                    "spec_tokens_details", collect_sglext(empty_req, all_plain)
                )

        # Normalized choice count covers template prompt folding, n>1 expansion,
        # and released single-prompt input_ids.
        def make_norm_stream(*, normalize: bool, release_input_ids: bool = False):
            async def _gen(adapted_req, raw_req):
                if normalize:
                    adapted_req.normalize_batch_and_arguments()
                if release_input_ids:
                    adapted_req.input_ids = None
                yield _spec_result(0)

            return _gen

        qwen_base = batch_req.model_copy(
            update={"prompt": ["def foo():", "def bar():"], "max_tokens": 16}
        )
        for suffix, normalize, expected_len in (
            ("return 1", False, None),
            ("return 1", True, None),
            ("", True, 2),
        ):
            with (
                self.subTest(
                    case="qwen_coder_suffix", suffix=suffix, normalize=normalize
                ),
                patch.object(
                    self.template_manager, "completion_template_name", "qwen_coder"
                ),
                patch(
                    "sglang.srt.parser.code_completion_parser.completion_template_name",
                    "qwen_coder",
                ),
            ):
                details = collect_sglext(
                    qwen_base.model_copy(update={"suffix": suffix}),
                    make_norm_stream(normalize=normalize),
                )["spec_tokens_details"]
                if expected_len is None:
                    self.assertIsInstance(details, dict)
                    self.assertEqual(details["spec_cap_length"], 1.0)
                else:
                    self.assertIsInstance(details, list)
                    self.assertEqual(len(details), expected_len)

        with self.subTest(case="normalized_batch_n2_no_double_count"):
            details = collect_sglext(
                batch_req.model_copy(update={"n": 2}),
                make_norm_stream(normalize=True),
            )["spec_tokens_details"]
            self.assertIsInstance(details, list)
            self.assertEqual(len(details), 4)

        with self.subTest(case="normalized_single_input_ids_released"):
            details = collect_sglext(
                batch_req.model_copy(update={"prompt": [1, 2, 3]}),
                make_norm_stream(normalize=True, release_input_ids=True),
            )["spec_tokens_details"]
            self.assertIsInstance(details, dict)
            self.assertEqual(details["spec_cap_length"], 1.0)

    def test_streaming_cached_tokens_details_emits_sglext(self):
        """Test that streaming completion responses emit cached token details in sglext."""

        async def _mock_generate_with_cached_tokens_details(*args, **kwargs):
            yield {
                "text": "Cached response",
                "meta_info": {
                    "id": "cmpl-cache-test",
                    "prompt_tokens": 10,
                    "completion_tokens": 2,
                    "cached_tokens": 6,
                    "cached_tokens_details": {
                        "device": 4,
                        "host": 1,
                        "storage": 1,
                        "storage_backend": "file",
                    },
                    "finish_reason": {"type": "stop", "matched": None},
                    "output_token_logprobs": None,
                    "output_top_logprobs": None,
                },
                "index": 0,
            }

        self.sc.tokenizer_manager.generate_request = (
            _mock_generate_with_cached_tokens_details
        )

        req = CompletionRequest(
            model="x",
            prompt="Hello world",
            max_tokens=100,
            stream=True,
            return_cached_tokens_details=True,
        )

        adapted_request, _ = self.sc._convert_to_internal_request(req)

        async def run_stream():
            chunks = []
            async for chunk in self.sc._generate_completion_stream(
                adapted_request, req, self.fastapi_request
            ):
                chunks.append(chunk)
            return chunks

        loop = get_or_create_event_loop()
        chunks = loop.run_until_complete(run_stream())

        sglext_chunks = []
        for chunk in chunks:
            if not chunk.startswith("data: ") or chunk.strip() == "data: [DONE]":
                continue
            data = json.loads(chunk[len("data: ") :])
            if "sglext" in data:
                sglext_chunks.append(data)

        self.assertEqual(len(sglext_chunks), 1)
        self.assertEqual(sglext_chunks[0]["choices"], [])
        self.assertEqual(
            sglext_chunks[0]["sglext"]["cached_tokens_details"],
            {
                "device": 4,
                "host": 1,
                "storage": 1,
                "storage_backend": "file",
            },
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
