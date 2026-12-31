import asyncio
import json
import math
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest
from tokenizers import (
    AddedToken,
    Tokenizer,
    decoders,
    models,
    normalizers,
    pre_tokenizers,
)
from transformers import Ministral3Config, PreTrainedTokenizerFast

from sglang.srt.configs.nemotron_decision import (
    is_nemotron_decision,
    load_nemotron_decision_config,
    nemotron_decision_attention_layout,
)
from sglang.srt.entrypoints.systemone.nemotron_decision import (
    NemotronDecisionEncoder,
    _RequestCache,
)
from sglang.srt.runtime_context import get_context, override_platform
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=15, suite="base-a-test-cpu")


class TestNemotronDecisionEncoding(CustomTestCase):
    def setUp(self):
        vocab = {
            c: i for i, c in enumerate(sorted(pre_tokenizers.ByteLevel.alphabet()))
        }
        backend = Tokenizer(models.BPE(vocab=vocab, merges=[]))
        backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
        backend.decoder = decoders.ByteLevel()
        self.tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend)
        self.tokenizer.add_special_tokens(
            {
                "additional_special_tokens": [
                    "<SPECIAL_100>",
                    "<|im_end|>",
                    "<SPECIAL_101>",
                ]
            }
        )
        self.metadata = {
            "labels": {
                "choice": ["A", "C", "B"],
                "score": ["B", "A", "C"],
                "noul": ["C", "A"],
            },
            "temperature": {"choice": 1.0, "score": 1.0, "noul": 1.0},
            "max_questions": 2,
            "max_input_tokens": 4096,
            "max_candidates_per_read": 3,
            "chat_template": "{{ decision_content }}<SPECIAL_100>",
        }
        self.config = Ministral3Config(
            architectures=["NemotronForDecision"],
            is_causal=False,
            mask_token_id=self.tokenizer.convert_tokens_to_ids("<SPECIAL_100>"),
        )
        self.encoder = NemotronDecisionEncoder(
            config=self.config,
            metadata=self.metadata,
            tokenizer=self.tokenizer,
            max_prompt_tokens=4096,
        )

    def _separator_encoder(self, separator="<SPECIAL_101>"):
        self.config.state_end_token_id = self.tokenizer.convert_tokens_to_ids(separator)
        return NemotronDecisionEncoder(
            config=self.config,
            metadata=self.metadata,
            tokenizer=self.tokenizer,
            max_prompt_tokens=4096,
        )

    def _assert_cached_content_matches_full_encoding(self, encoder, contents):
        expected = [encoder._encode_content(content) for content in contents]
        cache = _RequestCache()
        actual = [
            encoder._encode_content(content, prefix_cache=cache) for content in contents
        ]
        self.assertEqual(actual, expected)

    def test_state_tokens_are_reused_only_within_each_interleaved_request(self):
        questions = {
            "city": SimpleNamespace(
                type="choice",
                instructions="Which city?",
                criteria={"Paris": "Paris", "Berlin": "Berlin"},
            ),
            "present": SimpleNamespace(
                type="noul", instructions="Is Paris present?", criteria=None
            ),
        }
        states = [
            {"city": "Paris " * 100, "literal": "<SPECIAL_101>"},
            {"city": "Berlin " * 100, "literal": "<SPECIAL_100>"},
            {"city": "Paris " * 100, "literal": "<SPECIAL_101>"},
        ]
        encoder = self._separator_encoder()
        expected = [
            [encoder.encode(state, question, {}) for question in questions.values()]
            for state in states
        ]
        with patch.object(
            self.tokenizer, "encode", wraps=self.tokenizer.encode
        ) as tokenize:
            requests = [
                encoder.encode_questions(state, questions, {}) for state in states
            ]
            actual = [[next(request)] for request in requests]
            for index, request in enumerate(requests):
                actual[index].append(next(request))
            self.assertEqual(actual, expected)
            self.assertEqual(
                sum('"state"' in call.args[0] for call in tokenize.call_args_list),
                len(states),
            )

    def test_cached_prefix_checks_only_tail_and_preserves_validation(self):
        state = {"city": "Paris " * 100}
        questions = {
            "q1": SimpleNamespace(type="noul", instructions="First?", criteria=None),
            "q2": SimpleNamespace(type="noul", instructions="Second?", criteria=None),
            "q3": SimpleNamespace(type="noul", instructions="Third?", criteria=None),
        }
        encoder = self._separator_encoder()
        expected = [encoder.encode(state, q, {}) for q in questions.values()]
        checked = []
        orig_check = encoder._check_prompt

        def record_check(ids, *, cached_prefix=False):
            checked.append((len(ids), cached_prefix))
            return orig_check(ids, cached_prefix=cached_prefix)

        with patch.object(encoder, "_check_prompt", side_effect=record_check):
            actual = list(encoder.encode_questions(state, questions, {}))

        self.assertEqual(actual, expected)
        prefix_len = len(encoder.packing_prefix(expected[0][0]))
        self.assertEqual(
            checked,
            [
                (len(expected[0][0]), False),
                (len(expected[1][0]) - prefix_len, True),
                (len(expected[2][0]) - prefix_len, True),
            ],
        )

        # Cached prefix hits must reject every invalid tail or prefix mutation
        # with the same ValueError as full-prompt validation.
        cases = (
            (
                "missing trailing mask",
                "{% if 'Bad?' in decision_content %}{{ decision_content }}"
                "{% else %}{{ decision_content }}<SPECIAL_100>{% endif %}",
                "trailing mask",
            ),
            (
                "duplicate mask in tail",
                "{% if 'Bad?' in decision_content %}{{ decision_content }}<SPECIAL_100><SPECIAL_100>"
                "{% else %}{{ decision_content }}<SPECIAL_100>{% endif %}",
                "trailing mask",
            ),
            (
                "tokens after mask",
                "{% if 'Bad?' in decision_content %}{{ decision_content }}<SPECIAL_100>extra"
                "{% else %}{{ decision_content }}<SPECIAL_100>{% endif %}",
                "trailing mask",
            ),
            (
                "mask added to prefix",
                "{% if 'Bad?' in decision_content %}<SPECIAL_100>{{ decision_content }}<SPECIAL_100>"
                "{% else %}{{ decision_content }}<SPECIAL_100>{% endif %}",
                "trailing mask",
            ),
            (
                "duplicate state-end in tail",
                "{% if 'Bad?' in decision_content %}{{ decision_content }}<SPECIAL_101><SPECIAL_100>"
                "{% else %}{{ decision_content }}<SPECIAL_100>{% endif %}",
                "state-end",
            ),
        )
        bad_questions = {
            "ok": SimpleNamespace(type="noul", instructions="First?", criteria=None),
            "bad": SimpleNamespace(type="noul", instructions="Bad?", criteria=None),
        }
        for name, template, message in cases:
            with self.subTest(case=name):
                self.metadata["chat_template"] = template
                bad_encoder = self._separator_encoder()
                encoded = bad_encoder.encode_questions(state, bad_questions, {})
                self.assertEqual(
                    next(encoded), bad_encoder.encode(state, bad_questions["ok"], {})
                )
                with self.assertRaisesRegex(ValueError, message):
                    next(encoded)

        # An unchecked _encode_content call must not cache a prefix that
        # already contains mask_token_id.
        self.metadata["chat_template"] = "{{ decision_content }}<SPECIAL_100>"
        poison_encoder = self._separator_encoder()
        poison_encoder.metadata["chat_template"] = (
            "<SPECIAL_100>{{ decision_content }}<SPECIAL_100>"
        )
        cache = _RequestCache()
        poison_encoder._encode_content(
            dict(state=state, question="First?", options=[]), prefix_cache=cache
        )
        self.assertEqual(cache.prefix_ids, {})
        with self.assertRaisesRegex(ValueError, "trailing mask"):
            poison_encoder.encode(state, bad_questions["ok"], {}, prefix_cache=cache)

        # Even if tokenization emits an extra state_end_token_id in tail[1:],
        # cached_prefix validation still rejects it.
        self.metadata["chat_template"] = "{{ decision_content }}<SPECIAL_100>"
        tail_sep_encoder = self._separator_encoder()
        with self.assertRaisesRegex(ValueError, "state-end"):
            tail_sep_encoder._check_prompt(
                [
                    tail_sep_encoder.state_end_token_id,
                    tail_sep_encoder.mask_token_id,
                ],
                cached_prefix=True,
            )

    def test_reuse_preserves_template_prefixes_and_added_token_whitespace(self):
        self.tokenizer.add_special_tokens(
            {
                "additional_special_tokens": [
                    AddedToken("<SPECIAL_101>", rstrip=True, normalized=False)
                ]
            }
        )
        questions = {
            name: SimpleNamespace(type="noul", instructions=text, criteria=None)
            for name, text in enumerate(("Ready?", "Is the city present?", "Ready?"))
        }
        for template in (
            "{{ decision_content | replace('<SPECIAL_101>', '<SPECIAL_101>   ') }}<SPECIAL_100>",
            "{{ decision_content | length }}:{{ decision_content }}<SPECIAL_100>",
        ):
            with self.subTest(template=template):
                self.metadata["chat_template"] = template
                encoder = self._separator_encoder()
                state = {"city": "Montréal", "escaped": r"\u003c", "quote": '"'}
                expected = [
                    encoder.encode(state, question, {})
                    for question in questions.values()
                ]
                self.assertEqual(
                    list(encoder.encode_questions(state, questions, {})), expected
                )

    def test_separator_text_inside_another_added_token_keeps_full_prompt_encoding(self):
        self.tokenizer.add_special_tokens(
            {"additional_special_tokens": ["prefix<SPECIAL_101>suffix"]}
        )
        self.metadata["chat_template"] = (
            "{% if 'Expand?' in decision_content %}"
            "{{ decision_content | replace('<SPECIAL_101>', 'prefix<SPECIAL_101>suffix') }}"
            "{% else %}{{ decision_content | replace('<SPECIAL_101>', 'prefix<SPECIAL_101>') }}"
            "{% endif %}<SPECIAL_100>"
        )
        encoder = self._separator_encoder()
        contents = [
            dict(state={"city": "Paris"}, question=question, options=[])
            for question in ("First?", "Expand?", "Expand? Again?", "First?")
        ]
        self._assert_cached_content_matches_full_encoding(encoder, contents)

    def test_word_boundary_separator_keeps_full_prompt_encoding(self):
        self.tokenizer.add_special_tokens(
            {
                "additional_special_tokens": [
                    AddedToken("<SPECIAL_101>", normalized=False, single_word=True)
                ]
            }
        )
        self.metadata["chat_template"] = (
            "{% if 'Expand?' in decision_content %}"
            "{{ decision_content | replace('<SPECIAL_101>', ' <SPECIAL_101>word') }}"
            "{% else %}{{ decision_content | replace('<SPECIAL_101>', ' <SPECIAL_101>') }}{% endif %}<SPECIAL_100>"
        )
        encoder = self._separator_encoder()
        self._assert_cached_content_matches_full_encoding(
            encoder,
            [
                dict(state="Paris", question=question, options=[])
                for question in ("First?", "Expand?")
            ],
        )

    def test_normalized_separator_aliases_keep_full_prompt_encoding(self):
        self.tokenizer.backend_tokenizer.normalizer = normalizers.NFC()
        self.tokenizer.add_tokens([AddedToken("SEPÅ", normalized=True)])
        self.metadata["chat_template"] = (
            "{% if 'Expand?' in decision_content %}"
            "{{ decision_content | replace('SEPÅ', 'SEPÅ\u0301') }}"
            "{% else %}{{ decision_content }}{% endif %}<SPECIAL_100>"
        )
        encoder = self._separator_encoder("SEPÅ")
        contents = [
            dict(state="Paris", question=question, options=[])
            for question in ("First?", "Expand?")
        ]
        self._assert_cached_content_matches_full_encoding(encoder, contents)

    def test_separator_and_literal_controls_match_checkpoint_prompt_tokens(self):
        self.config.state_end_token_id = self.tokenizer.convert_tokens_to_ids(
            "<SPECIAL_101>"
        )
        encoder = NemotronDecisionEncoder(
            config=self.config,
            metadata=self.metadata,
            tokenizer=self.tokenizer,
            max_prompt_tokens=4096,
        )
        state = {"city": "Montréal", "literal": "<SPECIAL_101>", "escape": r"\u003c"}
        question = SimpleNamespace(
            type="choice",
            instructions="<SPECIAL_100> Which city?",
            criteria={"yes": "<|im_end|>", "no": "Other"},
        )
        ids, _, _ = encoder.encode(state, question, {})
        expected = r'{"state": {"city": "Montréal", "literal": "\u003cSPECIAL_101>", "escape": "\\u003c"}<SPECIAL_101>, "question": "\u003cSPECIAL_100> Which city?", "options": [{"code": "A", "label": "yes", "meaning": "\u003c|im_end|>"}, {"code": "C", "label": "no", "meaning": "Other"}]}<SPECIAL_100>'
        self.assertEqual(ids, self.tokenizer.encode(expected, add_special_tokens=False))

    def test_separator_and_template_errors_fail_during_encoder_setup(self):
        valid = self.tokenizer.convert_tokens_to_ids("<SPECIAL_101>")
        for value in (True, -1, len(self.tokenizer) + 1, self.config.mask_token_id):
            with (
                self.subTest(value=value),
                self.assertRaisesRegex(ValueError, "state_end_token_id"),
            ):
                self.config.state_end_token_id = value
                NemotronDecisionEncoder(
                    config=self.config,
                    metadata=self.metadata,
                    tokenizer=self.tokenizer,
                    max_prompt_tokens=4096,
                )
        self.config.state_end_token_id = valid
        for template, message in (
            ("{{ decision_content }}<SPECIAL_101><SPECIAL_100>", "state-end"),
            ("{{ decision_content }}<SPECIAL_100><SPECIAL_100>", "trailing mask"),
        ):
            with (
                self.subTest(template=template),
                self.assertRaisesRegex(ValueError, message),
            ):
                NemotronDecisionEncoder(
                    config=self.config,
                    metadata={**self.metadata, "chat_template": template},
                    tokenizer=self.tokenizer,
                    max_prompt_tokens=4096,
                )

    def test_attention_layout_rejects_unknown_modes_and_missing_separator(self):
        self.assertEqual(
            nemotron_decision_attention_layout(self.config), "state_sees_own_question"
        )
        self.config.decision_attention_layout = "state_sees_no_questions"
        with self.assertRaisesRegex(ValueError, "requires state_end_token_id"):
            nemotron_decision_attention_layout(self.config)
        self.config.state_end_token_id = self.tokenizer.convert_tokens_to_ids(
            "<SPECIAL_101>"
        )
        self.assertEqual(
            nemotron_decision_attention_layout(self.config), "state_sees_no_questions"
        )
        for value in ("state_sees_all_questions", "state_sees_own_questions", None):
            self.config.decision_attention_layout = value
            with (
                self.subTest(value=value),
                self.assertRaisesRegex(ValueError, "decision_attention_layout"),
            ):
                nemotron_decision_attention_layout(self.config)

    def test_separator_packing_keeps_each_question_private_when_groups_split(self):
        from sglang.srt.entrypoints.systemone.nemotron_packing import (
            pack_decision_prompts,
        )

        self.config.state_end_token_id = self.tokenizer.convert_tokens_to_ids(
            "<SPECIAL_101>"
        )
        self.config.decision_attention_layout = "state_sees_no_questions"
        encoder = NemotronDecisionEncoder(
            config=self.config,
            metadata=self.metadata,
            tokenizer=self.tokenizer,
            max_prompt_tokens=4096,
        )
        prompts = [
            encoder.encode(
                {"literal": "<SPECIAL_101>", "city": "Montréal"},
                SimpleNamespace(
                    type="choice",
                    instructions=text,
                    criteria={"a": "Paris", "b": "Berlin"},
                ),
                {},
            )[0]
            for text in (
                "Shared question wording. First?",
                "Shared question wording. Second?",
                "Third?",
            )
        ]
        prefix = encoder.packing_prefix(prompts[0])
        self.assertEqual(prefix[-1], self.config.state_end_token_id)
        budget = len(prompts[0]) + len(prompts[1]) - len(prefix)
        groups = pack_decision_prompts(prompts, budget, prefix)
        self.assertEqual([indices for _, _, indices in groups], [[0, 1], [2]])
        for ids, layout, indices in groups:
            self.assertEqual(layout[0], len(prefix))
            at = len(prefix)
            for length, index in zip(layout[1:], indices):
                self.assertEqual(prefix + ids[at : at + length], prompts[index])
                at += length
        ((ids, layout, indices),) = pack_decision_prompts([prompts[0]], budget, prefix)
        self.assertEqual(
            (ids, layout, indices),
            (prompts[0], [len(prefix), len(prompts[0]) - len(prefix)], [0]),
        )
        with self.assertRaisesRegex(ValueError, "input token limit"):
            pack_decision_prompts(prompts, len(prompts[0]) - 1, prefix)

    def test_packed_reads_respect_the_candidate_budget(self):
        """Count shared labels per question and preserve score order across reads."""
        from sglang.srt.entrypoints.systemone.nemotron_packing import (
            score_packed_decisions,
        )

        async def generate_request(batch, request):
            indices = [batch.input_ids[pos] for pos in batch.token_indices_to_pool]
            reads.append(sum(widths[i] for i in indices))
            yield {
                "meta_info": {
                    "prompt_tokens": len(batch.input_ids),
                    "input_token_ids_logprobs": [
                        [(-i - token, token) for token in batch.token_ids_logprob]
                        for i in indices
                    ],
                }
            }

        self.enterContext(get_context().override_server_args(max_prefill_tokens=4096))
        manager = SimpleNamespace(
            max_req_input_len=4096, generate_request=generate_request
        )
        encoder = SimpleNamespace(
            max_prompt_tokens=4096, metadata={"max_candidates_per_read": 1024}
        )
        for widths, expected in (
            ([20] * 51 + [5], [1020, 5]),
            ([5] + [20] * 51, [1005, 20]),
        ):
            with self.subTest(expected=expected):
                reads = []
                result = asyncio.run(
                    score_packed_decisions(
                        manager,
                        encoder,
                        [[100, i] for i in range(len(widths))],
                        [list(range(width)) for width in widths],
                        request=None,
                        shared_prefix=[100],
                    )
                )
                self.assertEqual(reads, expected)
                self.assertEqual([len(row) for row in result.scores], widths)
                self.assertEqual(
                    [-row[0] for row in result.token_logprobs], list(range(len(widths)))
                )

    def test_packing_rejects_a_mismatched_boundary_instead_of_falling_back(self):
        from sglang.srt.entrypoints.systemone.nemotron_packing import (
            pack_decision_prompts,
        )

        self.assertEqual(
            pack_decision_prompts([[1, 2, 3]], 3, [1, 2]), [([1, 2, 3], [2, 1], [0])]
        )
        for prompts, prefix in (
            ([[1, 2, 3], [1, 9, 4]], [1, 2]),
            ([[1, 2, 3]], []),
            ([[1, 2]], [1, 2]),
        ):
            with (
                self.subTest(prompts=prompts, prefix=prefix),
                self.assertRaisesRegex(ValueError, "exact state-end boundary"),
            ):
                pack_decision_prompts(prompts, 8, prefix)
        with self.assertRaisesRegex(ValueError, "At least one"):
            pack_decision_prompts([], 8, [1])
        with self.assertRaisesRegex(ValueError, "must not be empty"):
            pack_decision_prompts([[]], 8, [1])

    def test_read_kwargs_are_validated_on_both_apis(self):
        from sglang.srt.entrypoints.openai.serving_decisions import (
            OpenAIServingDecisions,
        )
        from sglang.srt.entrypoints.systemone.protocol import (
            NemotronDecisionRequest,
            NemotronDecisionsRequest,
        )
        from sglang.srt.entrypoints.systemone.serving import SystemOneServing

        for cls, request in (
            (
                SystemOneServing,
                NemotronDecisionRequest(
                    model="test",
                    state="Paris",
                    questions={"q": {"type": "noul", "instructions": "In France?"}},
                ),
            ),
            (
                OpenAIServingDecisions,
                NemotronDecisionsRequest(
                    model="test",
                    input="Paris",
                    questions=[{"id": "q", "type": "yes_no", "question": "In France?"}],
                ),
            ),
        ):
            handler = object.__new__(cls)
            handler.question_encoder = self.encoder
            handler.joint_head_config = handler.pointer_head = (
                handler.decision_config
            ) = None
            handler.prompt_format_version = self.encoder.prompt_format_version
            handler._validate_server = lambda model: None
            handler._validate_images = lambda images: None
            for options in (
                None,
                {},
                {"decision_attention_layout": "state_sees_own_question"},
            ):
                with self.subTest(api=cls.route, options=options):
                    request.read_kwargs = options
                    self.assertIsNone(handler._validate_request(request))
            for options, message in (
                ({"layout": "state_sees_own_question"}, "unsupported read_kwargs"),
                (
                    {
                        "decision_attention_layout": "state_sees_own_question",
                        "unexpected": True,
                    },
                    "unsupported read_kwargs",
                ),
                (
                    {"decision_attention_layout": "state_sees_own_questions"},
                    "decision_attention_layout",
                ),
                ({"decision_attention_layout": True}, "decision_attention_layout"),
                (
                    {"decision_attention_layout": ["state_sees_no_questions"]},
                    "decision_attention_layout",
                ),
                (
                    {"decision_attention_layout": "state_sees_no_questions"},
                    "require state_end_token_id",
                ),
            ):
                with self.subTest(api=cls.route, options=options):
                    request.read_kwargs = options
                    self.assertIn(message, handler._validate_request(request))
            handler.question_encoder = None
            handler.template_manager = SimpleNamespace(reasoning_config=None)
            handler.reasoning_toggle = None
            for options in (None, {}):
                with self.subTest(api=cls.route, generic=True, options=options):
                    request.read_kwargs = options
                    self.assertIsNone(handler._validate_request(request))
            request.read_kwargs = {
                "decision_attention_layout": "state_sees_own_question"
            }
            self.assertIn(
                "does not support read_kwargs", handler._validate_request(request)
            )

    def test_packing_capability_uses_activation_dtype_and_separator_not_default_layout(
        self,
    ):
        import torch

        from sglang.srt.entrypoints.systemone.nemotron_decision import (
            create_decision_encoder,
        )

        self.enterContext(override_platform(is_cuda=True))
        self.enterContext(
            patch(
                "sglang.srt.configs.nemotron_decision.is_flashinfer_available",
                return_value=True,
            )
        )
        self.enterContext(get_context().override_server_args(device="cuda"))
        self._separator_encoder()
        model_config = SimpleNamespace(
            hf_config=self.config,
            nemotron_decision_config=self.metadata,
            dtype=torch.bfloat16,
        )
        for dtype in (torch.float16, torch.bfloat16, torch.float32):
            model_config.dtype = dtype
            encoder = create_decision_encoder(model_config, self.tokenizer, 4096)
            self.assertEqual(
                encoder.resolve_attention_layout(None), "state_sees_own_question"
            )
            if dtype == torch.float32:
                with self.assertRaisesRegex(ValueError, "activations"):
                    encoder.resolve_attention_layout(
                        {"decision_attention_layout": "state_sees_no_questions"}
                    )
            else:
                self.assertEqual(
                    encoder.resolve_attention_layout(
                        {"decision_attention_layout": "state_sees_no_questions"}
                    ),
                    "state_sees_no_questions",
                )
        self.config.decision_attention_layout = "state_sees_no_questions"
        with self.assertRaisesRegex(ValueError, "activations"):
            create_decision_encoder(model_config, self.tokenizer, 4096)

    def test_separate_default_rejects_packed_request_on_non_cuda(self):
        import torch

        from sglang.srt.entrypoints.systemone.nemotron_decision import (
            create_decision_encoder,
        )

        self._separator_encoder()
        model_config = SimpleNamespace(
            hf_config=self.config,
            nemotron_decision_config=self.metadata,
            dtype=torch.bfloat16,
        )
        for is_cuda, device, flashinfer in (
            (False, "xpu", True),
            (True, "cuda", False),
        ):
            with (
                self.subTest(is_cuda=is_cuda, device=device, flashinfer=flashinfer),
                override_platform(is_cuda=is_cuda),
                patch(
                    "sglang.srt.configs.nemotron_decision.is_flashinfer_available",
                    return_value=flashinfer,
                ),
                get_context().override_server_args(device=device),
            ):
                encoder = create_decision_encoder(model_config, self.tokenizer, 4096)
            self.assertEqual(
                encoder.resolve_attention_layout(None), "state_sees_own_question"
            )
            with self.assertRaisesRegex(ValueError, "require CUDA and FlashInfer"):
                encoder.resolve_attention_layout(
                    {"decision_attention_layout": "state_sees_no_questions"}
                )

    def test_layout_selection_stays_with_each_concurrent_request(self):
        from sglang.srt.entrypoints.openai.serving_decisions import (
            OpenAIServingDecisions,
        )
        from sglang.srt.entrypoints.systemone.protocol import NemotronDecisionRequest
        from sglang.srt.entrypoints.systemone.serving import SystemOneServing

        request = NemotronDecisionRequest(
            model="test",
            state="Paris",
            questions={"q": {"type": "noul", "instructions": "In France?"}},
        )
        packed_path = (
            "sglang.srt.entrypoints.systemone.nemotron_decision.score_packed_decisions"
        )
        for default in ("state_sees_own_question", "state_sees_no_questions"):
            self.config.decision_attention_layout = default
            encoder = self._separator_encoder()
            handler = object.__new__(SystemOneServing)
            handler.question_encoder = encoder
            handler.decision_config = handler.joint_head_config = (
                handler.pointer_head
            ) = None
            handler.default_chat_template_kwargs = {}
            handler.tokenizer_manager = SimpleNamespace(
                score_prompts=AsyncMock(return_value="separate")
            )
            options = [
                None,
                {"decision_attention_layout": "state_sees_no_questions"},
                {"decision_attention_layout": "state_sees_own_question"},
                {},
            ]

            async def score(option):
                adapted, _ = handler._convert_to_internal_request(request)
                return (await handler._score(adapted, None, read_kwargs=option))[2]

            async def score_all():
                return await asyncio.gather(*(score(option) for option in options))

            with patch(
                packed_path, new_callable=AsyncMock, return_value="packed"
            ) as packed:
                result = asyncio.run(score_all())
                expected = [
                    "packed"
                    if (option or {}).get("decision_attention_layout", default)
                    == "state_sees_no_questions"
                    else "separate"
                    for option in options
                ]
                self.assertEqual(result, expected)
                self.assertEqual(packed.await_count, expected.count("packed"))
                self.assertEqual(
                    handler.tokenizer_manager.score_prompts.await_count,
                    expected.count("separate"),
                )
                self.assertEqual(encoder.default_attention_layout, default)
                # Prompt replay is refused only for the layout selected by this request.
                replay = SimpleNamespace(
                    model="test",
                    images=[],
                    return_prompt_token_ids=True,
                    prompt_format_version=None,
                    chat_template_kwargs={},
                    read_kwargs=options[1],
                )
                handler.prompt_format_version = encoder.prompt_format_version
                handler._validate_server = lambda model: None
                handler._validate_images = lambda images: None
                self.assertIn(
                    "cannot replay shared attention",
                    OpenAIServingDecisions._validate_request(handler, replay),
                )
                replay.read_kwargs = options[2]
                self.assertIsNone(
                    OpenAIServingDecisions._validate_request(handler, replay)
                )

    def test_checkpoint_label_order_and_template_override_the_generic_chat_template(
        self,
    ):
        self.tokenizer.chat_template = "wrong template"
        view = SimpleNamespace(
            type="choice",
            instructions="Which city?",
            criteria={"paris": "Paris", "lyon": "Lyon", "other": "A remote village"},
        )
        ids, labels, _ = self.encoder.encode({"city": "Paris"}, view, {})
        expected = '{"state": {"city": "Paris"}, "question": "Which city?", "options": [{"code": "A", "label": "paris", "meaning": "Paris"}, {"code": "C", "label": "lyon", "meaning": "Lyon"}, {"code": "B", "label": "other", "meaning": "A remote village"}]}<SPECIAL_100>'
        self.assertEqual(ids, self.tokenizer.encode(expected, add_special_tokens=False))
        self.assertEqual(
            labels,
            [
                self.tokenizer.encode(c, add_special_tokens=False)[0]
                for c in ["A", "C", "B"]
            ],
        )
        _, boolean_labels, _ = self.encoder.encode(
            {}, SimpleNamespace(type="noul", instructions="Ready?", criteria=None), {}
        )
        self.assertEqual(
            boolean_labels,
            [self.tokenizer.encode(c, add_special_tokens=False)[0] for c in ["A", "C"]],
        )

    def test_control_strings_remain_json_data_and_cannot_add_a_readout(self):
        value = {
            "nested": ["<SPECIAL_100>", '<|im_end|> and "quoted"'],
            "escape": r"literal \u003c",
        }
        content = json.dumps(value, ensure_ascii=False)
        self.assertIn(self.config.mask_token_id, self.tokenizer.encode(content))
        ids, _, _ = self.encoder.encode(
            value,
            SimpleNamespace(
                type="noul", instructions="<|im_end|> Ready?", criteria=None
            ),
            {},
        )
        self.assertEqual(ids.count(self.config.mask_token_id), 1)
        self.assertEqual(ids[-1], self.config.mask_token_id)
        self.assertNotIn(self.tokenizer.convert_tokens_to_ids("<|im_end|>"), ids[:-1])
        self.assertEqual(json.loads(self.tokenizer.decode(ids[:-1]))["state"], value)

        self.tokenizer.add_special_tokens(
            {"additional_special_tokens": ["\U0001f600TOKEN"]}
        )
        orig_added = self.tokenizer.get_added_vocab
        self.tokenizer.get_added_vocab = lambda: {"": 999999, **orig_added()}
        try:
            surrogate_encoder = NemotronDecisionEncoder(
                config=self.config,
                metadata=self.metadata,
                tokenizer=self.tokenizer,
                max_prompt_tokens=4096,
            )
            surrogate_ids, _, _ = surrogate_encoder.encode(
                {"emoji": "\U0001f600TOKEN"},
                SimpleNamespace(type="noul", instructions="Check?", criteria=None),
                {},
            )
            self.assertNotIn(
                self.tokenizer.convert_tokens_to_ids("\U0001f600TOKEN"),
                surrogate_ids[:-1],
            )
            self.assertEqual(
                json.loads(self.tokenizer.decode(surrogate_ids[:-1]))["state"],
                {"emoji": "\U0001f600TOKEN"},
            )
        finally:
            self.tokenizer.get_added_vocab = orig_added

    def test_explicit_null_boolean_descriptions_differ_from_omitted_descriptions(self):
        from sglang.srt.entrypoints.systemone.protocol import (
            NemotronDecisionsRequest,
            SystemOneNoulCriteria,
        )

        for descriptions, meanings in (
            ({}, ["No, the condition does not hold.", "Yes, the condition holds."]),
            ({"yes": None, "no": None}, [None, None]),
        ):
            with self.subTest(descriptions=descriptions):
                question = SimpleNamespace(
                    type="noul",
                    instructions="Ready?",
                    criteria=SystemOneNoulCriteria(true=None, false=None)
                    if descriptions
                    else None,
                )
                ids, _, _ = self.encoder.encode({}, question, {})
                options = json.loads(self.tokenizer.decode(ids[:-1]))["options"]
                self.assertEqual([item["meaning"] for item in options], meanings)
                request = NemotronDecisionsRequest(
                    input={},
                    questions=[
                        {
                            "id": "q",
                            "type": "yes_no",
                            "question": "Ready?",
                            **descriptions,
                        }
                    ],
                )
                ((ids, _, _),) = self.encoder.encode_decisions(request, {})
                options = json.loads(self.tokenizer.decode(ids[:-1]))["options"]
                self.assertEqual([item["meaning"] for item in options], meanings)

    def test_encoder_rejects_prompt_and_candidate_limits_and_template_kwargs(self):
        view = SimpleNamespace(type="noul", instructions="Ready?", criteria=None)
        ids, _, _ = self.encoder.encode({}, view, {})
        self.encoder.max_prompt_tokens = len(ids)
        self.encoder.encode({}, view, {})
        self.encoder.max_prompt_tokens -= 1
        with self.assertRaisesRegex(ValueError, "cannot be chunked"):
            self.encoder.encode({}, view, {})
        with self.assertRaisesRegex(ValueError, "chat_template_kwargs"):
            self.encoder.encode({}, view, {"enable_thinking": False})
        question = SimpleNamespace(
            type="choice",
            criteria={"a": "A", "b": "B"},
            model_fields_set={"instructions"},
        )
        request = SimpleNamespace(questions={"q1": question, "q2": question})
        self.assertIsNone(self.encoder.validate_request(request))
        request.questions["q3"] = question
        self.assertIn("at most 2", self.encoder.validate_request(request))
        request.questions = {"q1": question}
        question.criteria.update(c="C", d="D")
        self.assertIn("2–3", self.encoder.validate_request(request))

        encoder = self._separator_encoder()
        first = encoder.encode({}, view, {})
        encoder.max_prompt_tokens = len(first[0])
        questions = {
            "short": view,
            "long": SimpleNamespace(
                type="noul", instructions="Ready? " * 100, criteria=None
            ),
        }
        encoded = encoder.encode_questions({}, questions, {})
        self.assertEqual(next(encoded), first)
        with self.assertRaisesRegex(ValueError, "question 'long'.*cannot be chunked"):
            next(encoded)

        from sglang.srt.entrypoints.systemone.serving import SystemOneServing

        chat_serving = SimpleNamespace(
            tokenizer_manager=SimpleNamespace(
                server_args=None,
                model_config=SimpleNamespace(
                    decision_config=None, joint_head_config=None, pointer_head=None
                ),
                tokenizer=self.tokenizer,
                max_req_input_len=4096,
            ),
            template_manager=SimpleNamespace(
                reasoning_config=None, suggested_reasoning_parser=None
            ),
            default_chat_template_kwargs={},
            chat_encoding_spec=None,
            _prompt_text_round_trip_is_lossy=False,
            reasoning_parser=None,
        )
        with patch(
            "sglang.srt.entrypoints.openai.serving_decisions.create_decision_encoder",
            side_effect=AssertionError("should reuse shared question_encoder"),
        ):
            reused = SystemOneServing(chat_serving, question_encoder=self.encoder)
        self.assertIs(reused.question_encoder, self.encoder)

    def test_serving_applies_each_question_temperature_without_changing_label_mass(
        self,
    ):
        from sglang.srt.entrypoints.systemone.protocol import NemotronDecisionRequest
        from sglang.srt.entrypoints.systemone.serving import SystemOneServing
        from sglang.srt.managers.tokenizer_manager_score_mixin import ScoreResult

        self.metadata["temperature"] = {"choice": 2.0, "score": 3.0, "noul": 0.5}
        self.metadata["max_questions"] = 3
        self.encoder = self._separator_encoder()
        request = NemotronDecisionRequest(
            model="decision-test",
            state={"city": "Paris"},
            questions={
                "city": {
                    "type": "choice",
                    "instructions": "Which city?",
                    "criteria": {"Paris": "Paris", "Berlin": "Berlin"},
                },
                "rating": {
                    "type": "score",
                    "instructions": "Rate the match.",
                    "criteria": [1 << 80, "high"],
                },
                "present": {"type": "noul", "instructions": "Is Paris present?"},
            },
        )
        result = ScoreResult(
            scores=[[0.9, 0.1], [1 / 9, 8 / 9], [0.6, 0.4]],
            token_logprobs=[
                [math.log(0.18), math.log(0.02)],
                [math.log(0.04), math.log(0.32)],
                [math.log(0.12), math.log(0.08)],
            ],
            prompt_tokens=123,
        )
        handler = object.__new__(SystemOneServing)
        handler.joint_head_config = None
        handler.pointer_head = None
        handler.decision_config = None
        handler.question_encoder = self.encoder
        handler.default_chat_template_kwargs = {}
        handler.tokenizer_manager = SimpleNamespace(
            served_model_name="decision-test",
            score_prompts=AsyncMock(return_value=result),
        )
        adapted, processed = handler._convert_to_internal_request(request)
        with patch.object(
            self.tokenizer, "encode", wraps=self.tokenizer.encode
        ) as tokenize:
            response = asyncio.run(
                handler._handle_non_streaming_request(adapted, processed, None)
            )
            self.assertEqual(
                sum('"state"' in call.args[0] for call in tokenize.call_args_list), 1
            )
        self.assertEqual(response.status_code, 200)
        answers = json.loads(response.body)["answers"]
        self.assertAlmostEqual(answers["city"]["probabilities"]["Paris"], 3 / 4)
        self.assertAlmostEqual(answers["city"]["probabilities"]["Berlin"], 1 / 4)
        self.assertAlmostEqual(answers["rating"]["probabilities"]["0"], 1 / 3)
        self.assertAlmostEqual(answers["rating"]["probabilities"]["1"], 2 / 3)
        self.assertAlmostEqual(answers["rating"]["score"], 2 / 3)
        self.assertAlmostEqual(answers["present"]["noul"], 9 / 13)
        for question_id, mass in (("city", 0.2), ("rating", 0.36), ("present", 0.2)):
            with self.subTest(question=question_id):
                self.assertAlmostEqual(answers[question_id]["x_label_mass"], mass)

        self.assertEqual(answers["rating"]["legend"]["0"], 1 << 80)
        request.questions["rating"].criteria[1] = "\ud800"
        adapted, processed = handler._convert_to_internal_request(request)
        with self.assertRaisesRegex(
            ValueError, "question 'rating': a level cannot be returned in the legend"
        ):
            asyncio.run(handler._handle_non_streaming_request(adapted, processed, None))
        self.assertEqual(handler.tokenizer_manager.score_prompts.await_count, 1)

    def test_decisions_prompt_version_calibration_and_checkpoint_limits(self):
        from sglang.srt.entrypoints.openai.serving_decisions import (
            OpenAIServingDecisions,
        )
        from sglang.srt.entrypoints.systemone.protocol import NemotronDecisionsRequest
        from sglang.srt.managers.tokenizer_manager_score_mixin import ScoreResult

        self.metadata["max_questions"] = 3
        self.metadata["temperature"] = {"choice": 2.0, "score": 0.5, "noul": 1.0}
        self.encoder = self._separator_encoder()
        request = NemotronDecisionsRequest(
            model="decision-test",
            input={"city": "Paris"},
            temperature=2.0,
            return_prompt_token_ids=True,
            questions=[
                {
                    "id": "city",
                    "type": "choice",
                    "question": "Which city?",
                    "options": [
                        {"name": "Paris", "description": "Paris"},
                        {"name": "Berlin", "description": "Berlin"},
                    ],
                },
                {
                    "id": "rating",
                    "type": "score",
                    "question": "Rate it.",
                    "levels": ["low", "high"],
                },
                {
                    "id": "present",
                    "type": "yes_no",
                    "question": "Is Paris present?",
                    "yes": "Paris is present",
                    "no": "Paris is absent",
                },
            ],
        )
        result = ScoreResult(
            scores=[[16 / 17, 1 / 17], [1 / 9, 8 / 9], [0.9, 0.1]],
            token_logprobs=[
                [math.log(0.16), math.log(0.01)],
                [math.log(0.04), math.log(0.32)],
                [math.log(0.18), math.log(0.02)],
            ],
            prompt_tokens=123,
        )
        handler = object.__new__(OpenAIServingDecisions)
        handler.default_chat_template_kwargs = {}
        handler.question_encoder = self.encoder
        handler.decision_config = None
        handler.prompt_format_version = self.encoder.prompt_format_version
        handler._validate_server = lambda model: None
        handler._validate_images = lambda images: None
        handler.tokenizer_manager = SimpleNamespace(
            score_prompts=AsyncMock(return_value=result)
        )
        self.assertIsNone(handler._validate_request(request))
        encoded, processed = handler._convert_to_internal_request(request)
        with patch.object(
            self.tokenizer, "encode", wraps=self.tokenizer.encode
        ) as tokenize:
            response = asyncio.run(
                handler._handle_non_streaming_request(encoded, processed, None)
            )
            self.assertEqual(
                sum('"state"' in call.args[0] for call in tokenize.call_args_list), 1
            )
        body = json.loads(response.body)
        self.assertEqual(body["prompt_format_version"], 2)
        answers = body["answers"]
        self.assertAlmostEqual(answers["city"]["probabilities"]["Paris"], 2 / 3)
        self.assertAlmostEqual(answers["rating"]["score"], 8 / 9)
        self.assertAlmostEqual(answers["present"]["probabilities"]["yes"], 3 / 4)
        for key, mass in (("city", 0.17), ("rating", 0.36), ("present", 0.2)):
            self.assertAlmostEqual(answers[key]["label_mass"], mass)
        prompt = json.loads(
            self.tokenizer.decode(answers["present"]["prompt_token_ids"][:-1]).replace(
                self.encoder.state_end_token, ""
            )
        )
        self.assertEqual(
            [x["meaning"] for x in prompt["options"]],
            ["Paris is absent", "Paris is present"],
        )
        self.assertEqual(
            answers["present"]["label_token_ids"],
            [self.tokenizer.encode(x, add_special_tokens=False)[0] for x in ["A", "C"]],
        )
        self.assertEqual(
            handler.tokenizer_manager.score_prompts.call_args.kwargs["temperature"], 1.0
        )
        request.prompt_format_version = 1
        self.assertIn("uses version 2", handler._validate_request(request))
        request.prompt_format_version = 2
        self.assertIsNone(handler._validate_request(request))
        self.metadata["max_questions"] = 2
        with self.assertRaisesRegex(ValueError, "at most 2"):
            list(handler._encoded_questions(request))

    def test_sidecar_validation_and_family_detection_do_not_capture_other_ministral_models(
        self,
    ):
        self.assertTrue(is_nemotron_decision(self.config))
        self.assertTrue(
            is_nemotron_decision(
                Ministral3Config(
                    architectures=["UnregisteredDecisionWrapper", "NemotronForDecision"]
                )
            )
        )
        self.assertFalse(
            is_nemotron_decision(
                Ministral3Config(
                    architectures=["Ministral3ForCausalLM", "NemotronForDecision"]
                )
            )
        )
        self.assertFalse(is_nemotron_decision(Ministral3Config(architectures=None)))
        self.assertFalse(
            is_nemotron_decision(
                Ministral3Config(
                    architectures=["Ministral3ForCausalLM"], is_causal=False
                )
            )
        )
        with tempfile.TemporaryDirectory() as path:
            root = Path(path)
            data = {k: v for k, v in self.metadata.items() if k != "chat_template"}
            (root / "decision.json").write_text(json.dumps(data))
            (root / "decision_template.jinja").write_text(
                self.metadata["chat_template"]
            )
            load_nemotron_decision_config(path, None)
            data["temperature"]["choice"] = 0
            (root / "decision.json").write_text(json.dumps(data))
            with self.assertRaisesRegex(ValueError, "temperatures"):
                load_nemotron_decision_config(path, None)
            data["temperature"]["choice"] = 1
            data["max_questions"] = 0
            (root / "decision.json").write_text(json.dumps(data))
            with self.assertRaisesRegex(ValueError, "max_questions"):
                load_nemotron_decision_config(path, None)
            data["max_questions"] = 2
            data["max_candidates_per_read"] = 1
            (root / "decision.json").write_text(json.dumps(data))
            with self.assertRaisesRegex(ValueError, "max_candidates_per_read"):
                load_nemotron_decision_config(path, None)

    def test_http_schema_selection_preserves_errors_and_extra_field_policy(self):
        from fastapi import FastAPI
        from fastapi.exceptions import RequestValidationError
        from fastapi.testclient import TestClient

        from sglang.srt.entrypoints.http_server import (
            configure_decision_openapi_schemas,
            systemone_decisions,
            v1_decisions_request,
            validation_exception_handler,
        )
        from sglang.srt.entrypoints.openai.chat_encoding_adapters import (
            OPENAI_CHAT_WIRE,
        )
        from sglang.srt.entrypoints.systemone.protocol import SystemOneRequest

        self.assertNotIn("packing", SystemOneRequest.model_fields)
        self.assertNotIn("long_mode", SystemOneRequest.model_fields)

        async def handle(request, raw_request):
            return request.model_dump()

        for native in (False, True):
            app = FastAPI()
            app.add_exception_handler(
                RequestValidationError, validation_exception_handler
            )
            serving = SimpleNamespace(
                question_encoder=self.encoder if native else None, handle_request=handle
            )
            app.state.systemone_serving = serving
            app.state.openai_serving_decisions = serving
            app.state.openai_serving_chat = SimpleNamespace(chat_wire=OPENAI_CHAT_WIRE)
            app.add_api_route("/v1/systemone", systemone_decisions, methods=["POST"])
            app.add_api_route("/v1/decisions", v1_decisions_request, methods=["POST"])
            configure_decision_openapi_schemas(app, native)
            with TestClient(app) as client:
                response = client.post(
                    "/v1/systemone", json={"model": "test", "state": "s"}
                )
                self.assertEqual(response.status_code, 422)
                self.assertEqual(len(response.json()["detail"]), 1)
                self.assertEqual(
                    response.json()["detail"][0]["loc"], ["body", "questions"]
                )
                for count in (100, 300):
                    payload = {
                        "model": "test",
                        "state": "s",
                        "questions": {
                            "q": {
                                "type": "choice",
                                "instructions": "Which?",
                                "criteria": {str(i): str(i) for i in range(count)},
                            }
                        },
                    }
                    valid = client.post("/v1/systemone", json=payload)
                    self.assertEqual(
                        valid.status_code, 200 if native or count == 100 else 422
                    )
                    response = client.post(
                        "/v1/systemone", json={**payload, "extra": True}
                    )
                    self.assertEqual(
                        response.status_code, 422 if native or count == 300 else 200
                    )
                score = {
                    "model": "test",
                    "state": "s",
                    "questions": {
                        "q": {
                            "type": "score",
                            "instructions": "Rate it",
                            "criteria": list(map(str, range(11))),
                        }
                    },
                }
                response = client.post("/v1/systemone", json=score)
                self.assertEqual(response.status_code, 200 if native else 422)
                payload = {
                    "model": "test",
                    "input": "s",
                    "questions": [
                        {
                            "id": "q",
                            "type": "score",
                            "question": "Rate it",
                            "levels": list(map(str, range(11))),
                        }
                    ],
                }
                response = client.post("/v1/decisions", json=payload)
                self.assertEqual(response.status_code, 200 if native else 400)
                payload["questions"][0]["levels"] = ["low", "high"]
                self.assertEqual(
                    client.post("/v1/decisions", json=payload).status_code, 200
                )
                for count in (26, 27):
                    payload = {
                        "model": "test",
                        "input": "s",
                        "questions": [
                            {
                                "id": "q",
                                "type": "choice",
                                "question": "Which?",
                                "options": [{"name": str(i)} for i in range(count)],
                            }
                        ],
                    }
                    response = client.post("/v1/decisions", json=payload)
                    self.assertEqual(
                        response.status_code, 200 if native or count == 26 else 400
                    )
                if native:
                    base = {
                        "model": "test",
                        "state": "s",
                        "questions": {
                            "q": {
                                "type": "noul",
                                "instructions": "Ready?",
                            }
                        },
                    }
                    self.assertEqual(
                        client.post(
                            "/v1/systemone", json={**base, "assets": {}}
                        ).status_code,
                        200,
                    )
                    self.assertEqual(
                        client.post(
                            "/v1/systemone", json={**base, "assets": {"k": "v"}}
                        ).status_code,
                        422,
                    )
                schema = client.get("/openapi.json").json()
                for route, native_name, key_field in (
                    ("/v1/systemone", "NemotronDecisionRequest", "state"),
                    ("/v1/decisions", "NemotronDecisionsRequest", "input"),
                ):
                    body = schema["paths"][route]["post"]["requestBody"]["content"][
                        "application/json"
                    ]["schema"]
                    self.assertNotIn("anyOf", body)
                    if native:
                        self.assertEqual(
                            body, {"$ref": f"#/components/schemas/{native_name}"}
                        )
                    else:
                        self.assertNotEqual(
                            body, {"$ref": f"#/components/schemas/{native_name}"}
                        )
                        resolved = (
                            schema["components"]["schemas"][
                                body["$ref"].rsplit("/", 1)[-1]
                            ]
                            if "$ref" in body
                            else body
                        )
                        self.assertIn(key_field, resolved["properties"])
                if native:
                    req_schema = schema["components"]["schemas"][
                        "NemotronDecisionRequest"
                    ]
                    self.assertIs(req_schema["additionalProperties"], False)
                    req_props = req_schema["properties"]
                    self.assertNotIn("packing", req_props)
                    self.assertIn("long_mode", req_props)
                    self.assertIn("assets", req_props)
                    configure_decision_openapi_schemas(app, False)
                    restored = client.get("/openapi.json").json()
                    self.assertNotIn(
                        "NemotronDecisionRequest",
                        restored.get("components", {}).get("schemas", {}),
                    )
                    self.assertNotEqual(
                        restored["paths"]["/v1/systemone"]["post"]["requestBody"][
                            "content"
                        ]["application/json"]["schema"],
                        {"$ref": "#/components/schemas/NemotronDecisionRequest"},
                    )


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
