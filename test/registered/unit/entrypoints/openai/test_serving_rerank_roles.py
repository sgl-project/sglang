"""Unit tests for srt/entrypoints/openai/serving_rerank"""

import asyncio
import unittest
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock

from sglang.srt.configs.embedding_model_spec import (
    RerankInputFormat,
    resolve_embedding_model_spec,
)
from sglang.srt.entrypoints.openai.protocol import V1RerankReqInput
from sglang.srt.managers.tokenizer_manager_score_mixin import ScoreResult
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

from sglang.srt.entrypoints.openai.serving_rerank import OpenAIServingRerank

# Qwen/Qwen3-Reranker-0.6B chat_template.jinja, pinned at HF revision e61197ed; it may drift upstream.
# https://huggingface.co/Qwen/Qwen3-Reranker-0.6B/blob/e61197ed/chat_template.jinja
QWEN3_RERANKER_CHECKPOINT_TEMPLATE = """{%- set instruction = messages | selectattr("role", "eq", "system") | map(attribute="content") | first | default("Given a web search query, retrieve relevant passages that answer the query") -%}
{%- set query_text = messages | selectattr("role", "eq", "query") | map(attribute="content") | first -%}
{%- set document_text = messages | selectattr("role", "eq", "document") | map(attribute="content") | first -%}
<|im_start|>system
Judge whether the Document meets the requirements based on the Query and the Instruct provided. Note that the answer can only be "yes" or "no".<|im_end|>
<|im_start|>user
<Instruct>: {{ instruction }}
<Query>: {{ query_text }}
<Document>: {{ document_text }}<|im_end|>
<|im_start|>assistant
<think>

</think>


"""

# The invariant: a user-role template keeps receiving two `user` messages.
USER_ROLE_TEMPLATE = (
    'Note that the answer can only be "yes" or "no". '
    "{% for message in messages if message.role == 'user' %}"
    "<Part>: {{ message.content }};{% endfor %}"
)


class _DummyModelConfig:
    embedding_model_spec = resolve_embedding_model_spec(
        [], is_embedding_requested=False, is_embedding_gemma=False
    )
    is_generation = True
    model_path = "Qwen/Qwen3-Reranker-0.6B"


class _DummyTokenizerManager:
    server_args = object()
    model_config = _DummyModelConfig()

    def __init__(self, chat_template, captured):
        self.tokenizer = Mock()
        self.tokenizer.chat_template = chat_template
        self._captured = captured

    async def score_prompts(self, prompts, label_token_ids, apply_softmax, request):
        self._captured.extend(prompts)
        return ScoreResult(scores=[[0.9, 0.1] for _ in prompts], prompt_tokens=1)

    async def generate_request(self, *_args, **_kwargs):
        raise AssertionError("generate_request should not be called by the rerank path")


class TestServingRerankTemplateRoles(CustomTestCase):
    def _prompts(self, chat_template, request):
        captured = []
        handler = OpenAIServingRerank(_DummyTokenizerManager(chat_template, captured))
        adapted, _ = handler._convert_to_internal_request(request)
        asyncio.run(handler._handle_non_streaming_request(adapted, request, Mock()))
        return captured

    def test_qwen3_checkpoint_template_renders_query_and_document(self):
        """The prompt handed to score_prompts must contain the query and the document."""
        request = V1RerankReqInput(
            query="What is the capital of France?",
            documents=[
                "Paris is the capital of France.",
                "Bananas are rich in potassium.",
            ],
        )

        prompts = self._prompts(QWEN3_RERANKER_CHECKPOINT_TEMPLATE, request)

        self.assertEqual(len(prompts), 2)
        self.assertIn("<Query>: What is the capital of France?\n", prompts[0])
        self.assertIn("<Document>: Paris is the capital of France.", prompts[0])
        self.assertIn("<Document>: Bananas are rich in potassium.", prompts[1])
        self.assertIn("<Instruct>: Given a web search query", prompts[0])

    def test_qwen3_checkpoint_template_uses_request_instruct(self):
        """A request instruct must reach the checkpoint template, which reads it from a system message."""
        request = V1RerankReqInput(
            query="q",
            documents=["d"],
            instruct="Retrieve semantically similar text.",
        )

        prompts = self._prompts(QWEN3_RERANKER_CHECKPOINT_TEMPLATE, request)

        self.assertIn("<Instruct>: Retrieve semantically similar text.", prompts[0])
        self.assertNotIn("<Instruct>: Given a web search query", prompts[0])

    def test_user_role_template_keeps_user_messages(self):
        """A selectattr example inside a Jinja comment is not a role filter."""
        template = (
            '{# e.g. messages | selectattr("role", "eq", "query") | first, '
            'messages | selectattr("role", "eq", "document") | first #}'
            + USER_ROLE_TEMPLATE
        )
        request = V1RerankReqInput(query="capital of France", documents=["Paris"])

        prompts = self._prompts(template, request)

        self.assertIn("<Part>: capital of France;", prompts[0])
        self.assertIn("<Part>: Paris;", prompts[0])

    def test_role_filters_on_other_collections_keep_user_messages(self):
        template = (
            '{% set q = examples | selectattr("role", "eq", "query") | list %}'
            '{% set d = examples | selectattr("role", "eq", "document") | list %}'
            + USER_ROLE_TEMPLATE
        )
        request = V1RerankReqInput(query="capital of France", documents=["Paris"])

        prompts = self._prompts(template, request)

        self.assertIn("<Part>: capital of France;", prompts[0])
        self.assertIn("<Part>: Paris;", prompts[0])

    def test_role_filters_in_a_macro_keep_user_messages(self):
        """A macro's own `messages` parameter is not the request's messages."""
        template = (
            "{% macro example(messages) %}"
            '{{ messages | selectattr("role", "eq", "query") | map(attribute="content") | first }}'
            " => "
            '{{ messages | selectattr("role", "eq", "document") | map(attribute="content") | first }}'
            "{% endmacro %}"
            '{% set few_shot = [{"role": "query", "content": "q1"}, '
            '{"role": "document", "content": "d1"}] %}'
            "Example: {{ example(few_shot) }};" + USER_ROLE_TEMPLATE
        )
        request = V1RerankReqInput(query="capital of France", documents=["Paris"])

        prompts = self._prompts(template, request)

        self.assertIn("<Part>: capital of France;", prompts[0])
        self.assertIn("<Part>: Paris;", prompts[0])

    def test_rebound_messages_keeps_user_messages(self):
        """A template that saves the request's list and rebinds `messages` still renders both inputs."""
        template = (
            "{% set incoming = messages %}"
            '{% set messages = [{"role": "query", "content": "example-q"}, '
            '{"role": "document", "content": "example-d"}] %}'
            '{% set q = messages | selectattr("role", "eq", "query") | list %}'
            '{% set d = messages | selectattr("role", "eq", "document") | list %}'
            'Example: {{ q | map(attribute="content") | first }}'
            ' => {{ d | map(attribute="content") | first }}. '
            + USER_ROLE_TEMPLATE.replace("in messages", "in incoming")
        )
        request = V1RerankReqInput(query="capital of France", documents=["Paris"])

        prompts = self._prompts(template, request)

        self.assertIn("<Part>: capital of France;", prompts[0])
        self.assertIn("<Part>: Paris;", prompts[0])

    def test_checkpoint_template_with_trailing_comma_is_detected(self):
        """A trailing comma in the selectattr call does not change the role filter."""
        template = QWEN3_RERANKER_CHECKPOINT_TEMPLATE.replace(
            'selectattr("role", "eq", "query")', 'selectattr("role", "eq", "query",)'
        )
        request = V1RerankReqInput(query="capital of France", documents=["Paris"])

        prompts = self._prompts(template, request)

        self.assertIn("<Query>: capital of France", prompts[0])
        self.assertIn("<Document>: Paris", prompts[0])

    def test_instruct_without_system_selector_keeps_two_messages(self):
        """A role-selecting template that unpacks `messages` into two names keeps working when `instruct` is set."""
        template = (
            '{% set q = messages | selectattr("role", "eq", "query") | map(attribute="content") | first %}'
            '{% set d = messages | selectattr("role", "eq", "document") | map(attribute="content") | first %}'
            "{% set q0, d0 = messages %}"
            'Note that the answer can only be "yes" or "no". '
            "<Query>: {{ q }}<Document>: {{ d }}<Pos>: {{ q0.content }}|{{ d0.content }}"
        )
        request = V1RerankReqInput(
            query="capital of France", documents=["Paris"], instruct="Any instruction"
        )

        prompts = self._prompts(template, request)

        self.assertEqual(
            prompts,
            [
                'Note that the answer can only be "yes" or "no". '
                "<Query>: capital of France<Document>: Paris<Pos>: capital of France|Paris"
            ],
        )

    def test_system_selector_in_output_expression_receives_instruct(self):
        """A system filter inside `{{ ... }}` still receives the request instruct."""
        template = (
            '{% set q = messages | selectattr("role", "eq", "query") | map(attribute="content") | first %}'
            '{% set d = messages | selectattr("role", "eq", "document") | map(attribute="content") | first %}'
            'Note that the answer can only be "yes" or "no". '
            '<Instruct>: {{ messages | selectattr("role", "eq", "system") | map(attribute="content") | first | default("fallback") }}'
            "<Query>: {{ q }}<Document>: {{ d }}"
        )
        request = V1RerankReqInput(
            query="capital of France", documents=["Paris"], instruct="Any instruction"
        )

        prompts = self._prompts(template, request)

        self.assertIn("<Instruct>: Any instruction<Query>", prompts[0])

    def test_dict_chat_template_falls_back_to_cross_encoder(self):
        """A tokenizer with a dict chat_template must route to the cross-encoder path instead of raising AttributeError."""

        class _CrossEncoderTM(_DummyTokenizerManager):
            model_config = SimpleNamespace(
                is_generation=False,
                model_path="BAAI/bge-reranker-v2-m3",
                embedding_model_spec=_DummyModelConfig.embedding_model_spec,
            )

            async def generate_request(self, adapted_request, raw_request):
                yield [{"embedding": [0.25]}, {"embedding": [0.8]}]

        tm = _CrossEncoderTM(
            {"default": "{% for m in messages %}{{ m.content }}{% endfor %}"}, []
        )
        tm.tokenizer.encode.return_value = [1]
        handler = OpenAIServingRerank(tm)
        request = V1RerankReqInput(query="capital", documents=["London", "Paris"])
        adapted, _ = handler._convert_to_internal_request(request)
        responses = asyncio.run(
            handler._handle_non_streaming_request(adapted, request, Mock())
        )
        self.assertEqual([r.index for r in responses], [1, 0])
        self.assertEqual([r.score for r in responses], [0.8, 0.25])

    def test_query_document_chat_keeps_embedding_path_in_non_streaming_handler(self):
        """A QUERY_DOCUMENT_CHAT reranker must execute its adapted EmbeddingReqInput even if chat_template matches Qwen3 heuristics."""

        class _QueryDocChatTM(_DummyTokenizerManager):
            def __init__(self):
                super().__init__(QWEN3_RERANKER_CHECKPOINT_TEMPLATE, [])
                self.tokenizer.encode.return_value = [1]
                self.tokenizer.apply_chat_template.side_effect = (
                    lambda messages, **_kw: (
                        f"{messages[0]['content']}|{messages[1]['content']}"
                    )
                )
                self.model_config = SimpleNamespace(
                    is_generation=False,
                    model_path="nvidia/nemotron-reranker",
                    embedding_model_spec=replace(
                        _DummyModelConfig.embedding_model_spec,
                        rerank_input_format=RerankInputFormat.QUERY_DOCUMENT_CHAT,
                    ),
                )

            async def generate_request(self, adapted_request, raw_request):
                yield [{"embedding": [0.9]}, {"embedding": [0.1]}]

        handler = OpenAIServingRerank(_QueryDocChatTM())
        request = V1RerankReqInput(query="q", documents=["d1", "d2"])
        adapted, _ = handler._convert_to_internal_request(request)
        responses = asyncio.run(
            handler._handle_non_streaming_request(adapted, request, Mock())
        )
        self.assertEqual([r.index for r in responses], [0, 1])
        self.assertEqual([r.score for r in responses], [0.9, 0.1])


if __name__ == "__main__":
    unittest.main(verbosity=2)
