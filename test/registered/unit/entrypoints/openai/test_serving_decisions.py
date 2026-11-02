"""Unit tests for /v1/decisions and /v1/systemone: request limits, prompt text, answer labels, and scoring."""

import asyncio
import copy
import json
import math
import re
import string
import unittest
from types import SimpleNamespace

import torch
from transformers import AutoTokenizer

from sglang.srt.entrypoints.openai import chat_encoding
from sglang.srt.entrypoints.openai.protocol import DecisionRequest
from sglang.srt.entrypoints.openai.serving_decisions import (
    OpenAIServingDecisions,
    _encode_labels,
)
from sglang.srt.entrypoints.systemone.protocol import SystemOneRequest
from sglang.srt.entrypoints.systemone.serving import (
    SystemOneServing,
)
from sglang.srt.managers.tokenizer_manager_score_mixin import TokenizerManagerScoreMixin
from sglang.srt.multimodal.processors.base_processor import MultimodalSpecialTokens
from sglang.srt.parser.jinja_template_utils import detect_jinja_template_content_format
from sglang.srt.parser.template_detection import (
    detect_reasoning_parser,
    detect_reasoning_pattern,
)
from sglang.srt.runtime_context import publish, restore_context, snapshot_context
from sglang.srt.server_args import ServerArgs
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=28, suite="base-a-test-cpu")

# Tokenizer files only, of a chat template that thinks by default.
TOKENIZER = "Qwen/Qwen3.5-35B-A3B"


def _question(kind, entries=None, question="Q"):
    """Options as a name to description map, levels as a list, or yes and no text."""
    body = {"type": kind, "question": question}
    if kind == "choice" and entries is not None:
        body["options"] = [
            {"name": name} if text is None else {"name": name, "description": text}
            for name, text in entries.items()
        ]
    elif kind == "score" and entries is not None:
        body["levels"] = entries
    elif entries is not None:
        body.update(entries)
    return body


def _request(input_, questions, **kwargs):
    """Questions as an id to question map, in order."""
    return DecisionRequest(
        input=input_,
        questions=[{"id": qid, **question} for qid, question in questions.items()],
        **kwargs,
    )


def _encoded(handler, request):
    """Prompt and label ids for every question, as the handler scores them."""
    encoded, _ = handler._convert_to_internal_request(request)
    prompts, label_ids, _ = zip(*encoded)
    return list(prompts), list(label_ids)


def _handler(
    manager,
    reasoning_config=None,
    reasoning_parser=None,
    lossy=False,
    serving_class=OpenAIServingDecisions,
):
    """Build the handler over the chat serving state the server builds at startup."""
    template = manager.tokenizer.chat_template
    force_reasoning, detected = detect_reasoning_pattern(template)
    if reasoning_config is None:
        reasoning_config = detected
    template_manager = SimpleNamespace(
        chat_template_name=None,
        jinja_template_content_format=detect_jinja_template_content_format(template),
        reasoning_config=reasoning_config,
        suggested_reasoning_parser=detect_reasoning_parser(
            template, manager.tokenizer, detected, force_reasoning
        ),
    )
    chat_serving = SimpleNamespace(
        tokenizer_manager=manager,
        template_manager=template_manager,
        default_chat_template_kwargs={},
        chat_encoding_spec=chat_encoding.resolve_chat_encoding_spec(
            hf_config=manager.model_config.hf_config,
            tokenizer=manager.tokenizer,
            tool_call_parser=None,
        ),
        _prompt_text_round_trip_is_lossy=lossy,
        reasoning_parser=reasoning_parser,
    )
    return serving_class(chat_serving)


class UnknownTokenizer:
    """Encodes every character as the same unknown token."""

    def encode(self, text, add_special_tokens=False):
        return [0] * len(text)


class PlainTokenizer:
    """A tokenizer outside transformers, without added-token metadata."""

    def __init__(self, tokenizer):
        self.chat_template = tokenizer.chat_template
        self.encode = tokenizer.encode
        self.apply_chat_template = tokenizer.apply_chat_template
        self.vocab_size = len(tokenizer)

    def __len__(self):
        return self.vocab_size


class ScoringManager(TokenizerManagerScoreMixin):
    """Replace only model execution with fixed full-vocabulary logprobs."""

    def __init__(
        self,
        tokenizer,
        is_generation=True,
        max_req_input_len=4090,
        architecture=None,
        **server_args,
    ):
        self.server_args = ServerArgs(model_path="dummy", **server_args)
        publish(self.server_args, role="test")
        self.tokenizer = tokenizer
        self.allow_auto_truncate = self.server_args.allow_auto_truncate
        self.model_config = SimpleNamespace(
            is_multimodal=True,
            hf_config=SimpleNamespace(
                architectures=[architecture or "Qwen3_5MoeForConditionalGeneration"],
                model_type="qwen3_5_moe",
            ),
            token_id_vocab_size=len(tokenizer),
            decision_config=None,
            joint_head_config=None,
            pointer_head=None,
        )
        pad, video = (
            tokenizer.encode(token, add_special_tokens=False)[0]
            for token in ("<|image_pad|>", "<|video_pad|>")
        )
        self.mm_processor = SimpleNamespace(
            mm_tokens=MultimodalSpecialTokens(
                image_token="<|vision_start|><|image_pad|><|vision_end|>",
                image_token_id=pad,
                image_token_regex=re.compile(
                    r"<\|vision_start\|>(?:<\|image_pad\|>)+<\|vision_end\|>|<image>"
                ),
                video_token_id=video,
            )
        )
        self.is_generation = is_generation
        self.max_req_input_len = max_req_input_len
        self.num_reserved_tokens = 0
        self.request_logger = SimpleNamespace(log_requests=False)
        generator = torch.Generator().manual_seed(0)
        logits = torch.randn(len(tokenizer), generator=generator, dtype=torch.float64)
        self.logprobs = torch.log_softmax(logits * 4, dim=0)
        self.requests = []
        self.adapter_logprobs = {}
        self.served_model_name = "served-model"

    def config_value(self, name):
        return None

    async def generate_request(self, request, raw_request):
        self.requests.append(request)
        request.normalize_batch_and_arguments()
        input_ids = request.input_ids
        if input_ids is None:
            input_ids = [
                self.tokenizer.encode(text, add_special_tokens=False)
                for text in request.text
            ]
        results = []
        for index, (ids, labels) in enumerate(
            zip(input_ids, request.token_ids_logprob)
        ):
            adapter = (
                request.lora_path[index] if request.lora_path is not None else None
            )
            values = (
                self.logprobs if adapter is None else self.adapter_logprobs[adapter]
            )
            logprobs = [(values[token].item(), token, None) for token in labels]
            meta = {"prompt_tokens": len(ids), "output_token_ids_logprobs": [logprobs]}
            results.append({"meta_info": meta})
        yield results


# Rendered lines of test_prompt_text by prompt format version.
PROMPT_FIXTURES = {
    1: {
        "choice": [
            'Question: {"question":"Which team?"}',
            "A: billing - Payments",
            "B: sales",
            'C: other - {"k":1}',
            "Answer with the letter of one option only.",
        ],
        "score": [
            "Question: Mood?",
            "0: Calm",
            "1: Angry",
            "Answer with the number of one level only.",
        ],
        "yes_no": [
            "Is the following true? Urgent",
            "no: Can wait",
            "Answer with yes or no only.",
        ],
    },
}


class TestDecisions(unittest.IsolatedAsyncioTestCase):
    @classmethod
    def setUpClass(cls):
        cls.tokenizer = AutoTokenizer.from_pretrained(TOKENIZER)

    def setUp(self):
        self.addCleanup(restore_context, snapshot_context())

    async def test_text_scoring_uses_adapter_weights(self):
        from sglang.srt.entrypoints.openai.protocol import ScoringRequest
        from sglang.srt.entrypoints.openai.serving_score import OpenAIServingScore

        manager = ScoringManager(self.tokenizer)
        labels = self.tokenizer.convert_tokens_to_ids(["A", "B"])
        manager.logprobs[labels] = torch.tensor(
            [math.log(0.25), math.log(0.75)], dtype=manager.logprobs.dtype
        )
        manager.logprobs = manager.logprobs.log_softmax(0)
        manager.adapter_logprobs["task"] = manager.logprobs.clone()
        manager.adapter_logprobs["task"][labels] = manager.logprobs[labels].flip(0)
        prompts = ["Which city?", "Which team should handle this billing ticket?"]
        score_serving = OpenAIServingScore(manager)
        for adapter, expected in ((None, [0.25, 0.75]), ("task", [0.75, 0.25])):
            with self.subTest(adapter=adapter):
                result = await manager.score_prompts(
                    prompts=prompts,
                    label_token_ids=labels,
                    apply_softmax=True,
                    lora_path=adapter,
                )
                self.assertEqual(len(result.scores), len(prompts))
                for row in result.scores:
                    self.assertEqual(len(row), len(expected))
                    for actual, probability in zip(row, expected):
                        self.assertAlmostEqual(actual, probability)
                model_name = (
                    manager.served_model_name
                    if adapter is None
                    else f"{manager.served_model_name}:{adapter}"
                )
                score_req = ScoringRequest(
                    model=model_name,
                    query="",
                    items=prompts,
                    label_token_ids=labels,
                    apply_softmax=True,
                )
                response = await score_serving._handle_non_streaming_request(
                    score_req, score_req, None
                )
                self.assertEqual(response.status_code, 200)
                for row in json.loads(response.body)["scores"]:
                    self.assertEqual(len(row), len(expected))
                    for actual, probability in zip(row, expected):
                        self.assertAlmostEqual(actual, probability)

    async def test_request_chat_template_needs_trust(self):
        # /v1/systemone takes its render kwargs from the same method.
        manager = ScoringManager(self.tokenizer)
        request = _request(
            "s",
            {"q": _question("yes_no")},
            chat_template_kwargs={"chat_template": "{{ messages }}"},
        )
        response = await _handler(manager).handle_request(request, None)
        self.assertEqual(response.status_code, 400)
        self.assertIn(
            "--trust-request-chat-template", json.loads(response.body)["message"]
        )
        self.assertEqual(manager.requests, [])

    def test_labels_are_vocabulary_tokens_after_the_non_thinking_prompt(self):
        handler = _handler(ScoringManager(self.tokenizer))
        questions = {
            "choice": _question("choice", {c: None for c in string.ascii_lowercase}),
            "score": _question("score", [str(i) for i in range(10)]),
            "yes_no": _question("yes_no"),
        }
        labels = [
            list(string.ascii_uppercase),
            [str(i) for i in range(10)],
            ["yes", "no"],
        ]
        label_ids = [self.tokenizer.convert_tokens_to_ids(t) for t in labels]
        # Other kwargs and a server default that thinks keep reasoning off.
        for kwargs, server_kwargs in (
            ({}, {}),
            ({"chat_template_kwargs": {}}, {}),
            ({"chat_template_kwargs": {"custom_flag": 1}}, {}),
            ({}, {"enable_thinking": True}),
        ):
            with self.subTest(kwargs=kwargs, server_kwargs=server_kwargs):
                handler.default_chat_template_kwargs = server_kwargs
                request = _request("s", questions, **kwargs)
                prompts, ids = _encoded(handler, request)
                self.assertEqual(ids, label_ids)
                for prompt in prompts:
                    self.assertTrue(
                        self.tokenizer.decode(prompt).endswith("</think>\n\n")
                    )
                    # The suffix check agrees with the whole-prompt check.
                    text = self.tokenizer.decode(prompt)
                    for question_labels, question_ids in zip(labels, label_ids):
                        self.assertEqual(
                            _encode_labels(
                                tokenizer=self.tokenizer,
                                prompt=text,
                                prompt_ids=prompt,
                                labels=question_labels,
                                added_tokens={},
                            ),
                            question_ids,
                        )

    def test_labels_must_be_distinct_tokens(self):
        with self.assertRaisesRegex(ValueError, "label 'B' is not one distinct"):
            _encode_labels(
                tokenizer=UnknownTokenizer(),
                prompt="p",
                prompt_ids=[0],
                labels=["A", "B"],
                added_tokens={},
            )

    async def test_questions_yield_to_other_requests(self):
        noul = {"type": "noul", "instructions": "x"}
        for route, handler, request in (
            (
                "decisions",
                _handler(ScoringManager(self.tokenizer)),
                _request("s", {q: _question("yes_no") for q in "abc"}),
            ),
            (
                "systemone",
                _handler(
                    ScoringManager(self.tokenizer), serving_class=SystemOneServing
                ),
                _systemone_request({q: noul for q in "abc"}),
            ),
        ):
            with self.subTest(route):
                events = []
                encoding_started = asyncio.Event()
                encode = handler._encode_question

                def recorded(**kwargs):
                    events.append("encode")
                    encoding_started.set()
                    return encode(**kwargs)

                async def other_request():
                    # Conversion may now yield before question encoding starts.
                    await encoding_started.wait()
                    for _ in range(3):
                        events.append("other")
                        await asyncio.sleep(0)

                handler._encode_question = recorded
                other = asyncio.create_task(other_request())
                response = await handler.handle_request(request, None)
                await asyncio.wait_for(other, timeout=5)
                self.assertEqual(response.status_code, 200)
                self.assertEqual(events, ["encode", "other"] * 3)

    async def test_returned_ids_are_the_scored_ids(self):
        manager = ScoringManager(self.tokenizer)
        request = _request(
            "s",
            {
                "team": _question("choice", {"a": None, "b": None}),
                "urgent": _question("yes_no"),
            },
            return_prompt_token_ids=True,
        )
        response = await _handler(manager).handle_request(request, None)
        answers = json.loads(response.body)["answers"]
        scored = manager.requests[0]
        self.assertEqual(
            [answers[q]["prompt_token_ids"] for q in ("team", "urgent")],
            scored.input_ids,
        )
        self.assertEqual(
            [answers[q]["label_token_ids"] for q in ("team", "urgent")],
            scored.token_ids_logprob,
        )

    async def test_refusals_name_the_question_and_skip_scoring(self):
        request = _request("s", {"first": _question("choice", {"a": None, "b": None})})
        prompt_len = len(
            _encoded(_handler(ScoringManager(self.tokenizer)), request)[0][0]
        )
        past_limit = ScoringManager(self.tokenizer, max_req_input_len=prompt_len - 1)
        # The label merges with the trailing space, or follows a split double space.
        trailing_space = "{{ messages[0]['content'] }}\nAnswer: "
        double_space = "{{ messages[0]['content'] }}\nAnswer:  "
        cases = {
            "generation model": (
                ScoringManager(self.tokenizer, is_generation=False),
                None,
            ),
            "context length": (past_limit, None),
            "label 'A' is not one distinct token": (
                ScoringManager(self.tokenizer),
                trailing_space,
            ),
            "label 'A' is not one distinct token after": (
                ScoringManager(self.tokenizer),
                double_space,
            ),
        }
        original_template = self.tokenizer.chat_template
        self.addCleanup(setattr, self.tokenizer, "chat_template", original_template)
        for message, (manager, template) in cases.items():
            with self.subTest(message):
                self.tokenizer.chat_template = template or original_template
                response = await _handler(manager).handle_request(request, None)
                self.assertEqual(response.status_code, 400)
                error = json.loads(response.body)["message"]
                self.assertIn(message, error)
                if message != "generation model":
                    self.assertIn("question 'first'", error)
                self.assertEqual(manager.requests, [])
        self.tokenizer.chat_template = original_template
        at_limit = ScoringManager(self.tokenizer, max_req_input_len=prompt_len)
        response = await _handler(at_limit).handle_request(request, None)
        self.assertEqual(response.status_code, 200)

    async def test_images_preserve_prompt_and_media_order_for_each_question(self):
        images = [
            {"url": "https://example.com/first.png", "detail": "high"},
            {"url": "https://example.com/second.png", "max_dynamic_patch": 4},
            "iVBORw0KGgo=",
        ]
        urls = [image if isinstance(image, str) else image["url"] for image in images]
        marker = "<|vision_start|><|image_pad|><|vision_end|>"
        for count in (1, 2, 3):
            cases = (
                (
                    OpenAIServingDecisions,
                    _request(
                        "Visible scene",
                        {
                            "q1": _question("yes_no"),
                            "q2": _question("score", ["a", "b"]),
                        },
                        images=images[:count],
                    ),
                ),
                (
                    SystemOneServing,
                    _systemone_request(
                        {
                            "q1": {"type": "noul", "instructions": "Visible?"},
                            "q2": {"type": "score", "criteria": ["a", "b"]},
                        },
                        images=images[:count],
                    ),
                ),
            )
            for serving_class, request in cases:
                with self.subTest(route=serving_class.route, images=count):
                    manager = ScoringManager(self.tokenizer)
                    handler = _handler(manager, serving_class=serving_class)
                    text_request = request.model_copy(update={"images": []})
                    text_prompts, text_labels = _encoded(handler, text_request)
                    response = await handler.handle_request(request, None)
                    self.assertEqual(response.status_code, 200, response.body)
                    self.assertEqual(len(manager.requests), 1)
                    generated = manager.requests[0]
                    self.assertEqual(generated.token_ids_logprob, text_labels)
                    self.assertEqual(len(generated.image_data), 2)
                    for index, media in enumerate(generated.image_data):
                        self.assertEqual([item.url for item in media], urls[:count])
                        self.assertEqual(media[0].detail, "high")
                        if count > 1:
                            self.assertEqual(media[1].max_dynamic_patch, 4)
                        prompt = self.tokenizer.decode(generated.input_ids[index])
                        self.assertEqual(prompt.count(marker), count)
                        self.assertEqual(
                            prompt.replace(marker, ""),
                            self.tokenizer.decode(text_prompts[index]),
                        )
                        self.assertTrue(all(item.url not in prompt for item in media))


def _systemone_request(questions, **kwargs):
    return SystemOneRequest(
        state="The integration keeps failing.",
        model="jev-latest",
        questions=questions,
        **kwargs,
    )


class TestSystemOne(unittest.IsolatedAsyncioTestCase):
    @classmethod
    def setUpClass(cls):
        cls.tokenizer = AutoTokenizer.from_pretrained(TOKENIZER)

    def setUp(self):
        self.addCleanup(restore_context, snapshot_context())

    def _serving(self, manager=None, **kwargs):
        return _handler(
            manager or ScoringManager(self.tokenizer),
            serving_class=SystemOneServing,
            **kwargs,
        )

    async def test_nemotron_adapter_requests_do_not_silently_read_the_base_model(self):
        tokenizer = copy.deepcopy(self.tokenizer)
        tokenizer.add_special_tokens({"additional_special_tokens": ["<SPECIAL_100>"]})
        manager = ScoringManager(tokenizer)
        manager.model_config.hf_config = SimpleNamespace(
            architectures=["NemotronForDecision"],
            model_type="ministral3",
            mask_token_id=tokenizer.convert_tokens_to_ids("<SPECIAL_100>"),
        )
        manager.model_config.dtype = torch.bfloat16
        manager.model_config.nemotron_decision_config = {
            "labels": {"choice": ["A", "B"], "score": ["A", "B"], "noul": ["A", "B"]},
            "temperature": {},
            "max_questions": 512,
            "max_input_tokens": 4096,
            "max_candidates_per_read": 2,
            "chat_template": "{{ decision_content }}<SPECIAL_100>",
        }
        manager.adapter_logprobs = {
            "first": manager.logprobs.roll(1),
            "second": manager.logprobs.roll(2),
        }
        from sglang.srt.entrypoints.systemone.protocol import NemotronDecisionsRequest

        question = {
            "q": {
                "type": "choice",
                "instructions": "Choose?",
                "criteria": {"a": "First", "b": "Second"},
            }
        }
        systemone = _systemone_request(question)
        decisions = NemotronDecisionsRequest(
            input=systemone.state,
            questions=[
                {
                    "id": "q",
                    **_question("choice", {"a": "First", "b": "Second"}, "Choose?"),
                }
            ],
        )
        for serving_class, base_request in (
            (SystemOneServing, systemone),
            (OpenAIServingDecisions, decisions),
        ):
            with self.subTest(route=serving_class.route):
                manager.requests.clear()
                serving = _handler(manager, serving_class=serving_class)
                requests_ = [
                    base_request.model_copy(
                        update={
                            "model": "served-model"
                            if adapter is None
                            else f"served-model:{adapter}"
                        }
                    )
                    for adapter in (None, "first", "second")
                ]
                responses = await asyncio.gather(
                    *(serving.handle_request(request, None) for request in requests_)
                )
                self.assertEqual(len(manager.requests), 3)
                actual = []
                for adapter, response, scored in zip(
                    (None, "first", "second"), responses, manager.requests
                ):
                    self.assertEqual(response.status_code, 200, response.body)
                    values = (
                        manager.logprobs
                        if adapter is None
                        else manager.adapter_logprobs[adapter]
                    )
                    expected = values[scored.token_ids_logprob[0]].softmax(0).tolist()
                    probabilities = json.loads(response.body)["answers"]["q"][
                        "probabilities"
                    ]
                    actual.append(list(probabilities.values()))
                    for probability, expected_probability in zip(
                        probabilities.values(), expected
                    ):
                        self.assertAlmostEqual(probability, expected_probability)
                self.assertNotEqual(actual[0], actual[1])
                self.assertNotEqual(actual[1], actual[2])

    async def test_answers_equal_v1_decisions_bit_for_bit(self):
        legend_level = {"label": "Angry"}
        systemone = _systemone_request(
            {
                "urgent": {"type": "noul", "instructions": "Needs an answer today"},
                "team": {
                    "type": "choice",
                    "instructions": "Which team?",
                    "criteria": {"billing": None, "technical": "Bugs", "sales": None},
                },
                "mood": {
                    "type": "score",
                    "instructions": "Mood?",
                    "criteria": ["Calm", "Civil", legend_level],
                },
            }
        )
        decisions = DecisionRequest(
            input=systemone.state,
            questions=[
                {"id": "urgent", "type": "yes_no", "question": "Needs an answer today"},
                _question(
                    "choice",
                    {"billing": None, "technical": "Bugs", "sales": None},
                    "Which team?",
                )
                | {"id": "team"},
                _question("score", ["Calm", "Civil", legend_level], "Mood?")
                | {"id": "mood"},
            ],
        )
        managers = [ScoringManager(self.tokenizer) for _ in range(2)]
        bodies = []
        for manager, handler, request in (
            (managers[0], self._serving(managers[0]), systemone),
            (managers[1], _handler(managers[1]), decisions),
        ):
            response = await handler.handle_request(request, None)
            self.assertEqual(response.status_code, 200)
            bodies.append(json.loads(response.body)["answers"])
        self.assertEqual(
            managers[0].requests[0].input_ids, managers[1].requests[0].input_ids
        )
        self.assertEqual(
            managers[0].requests[0].token_ids_logprob,
            managers[1].requests[0].token_ids_logprob,
        )
        systemone_answers, decision_answers = bodies
        for question_id, answer in systemone_answers.items():
            with self.subTest(question_id):
                expected = decision_answers[question_id]
                self.assertEqual(answer["x_label_mass"], expected["label_mass"])
                if question_id == "urgent":
                    self.assertEqual(answer["noul"], expected["probabilities"]["yes"])
                    continue
                self.assertEqual(answer["probabilities"], expected["probabilities"])
                key = "choice" if question_id == "team" else "score"
                self.assertEqual(answer[key], expected[key])


class TestStartLuxSystemOne(unittest.IsolatedAsyncioTestCase):
    """A StartLux checkpoint reads its own trained prompt and answer letters."""

    @classmethod
    def setUpClass(cls):
        cls.tokenizer = AutoTokenizer.from_pretrained(TOKENIZER)
        cls.letters = list(string.ascii_uppercase)
        cls.letter_ids = cls.tokenizer.convert_tokens_to_ids(cls.letters)

    def setUp(self):
        self.addCleanup(restore_context, snapshot_context())

    def _manager(self, decision_config=None, **kwargs):
        manager = ScoringManager(self.tokenizer, **kwargs)
        manager.model_config.decision_config = decision_config
        return manager

    def _serving(self, manager):
        return _handler(manager, serving_class=SystemOneServing)

    def _startlux(self, temperature=None):
        return {
            "format": "lodestar-letter-readout-v1",
            "codes": list(self.letters),
            "token_ids": list(self.letter_ids),
            "temperature_by_type": temperature
            or {"choice": 0.9503, "score": 1.0108, "noul": 1.376},
            "max_options_per_pass": 26,
            "wide_choice": {"group": 25, "keep": 3, "residual": 0.001},
        }

    def _expected(self, ids, temperature):
        weights = torch.softmax(self.manager.logprobs[ids] / temperature, dim=0)
        return weights

    async def test_the_prompt_is_the_trained_format(self):
        """The prompt literal is the trained one-pass prompt of StartLux-Decision."""
        self.manager = self._manager(self._startlux())
        request = _systemone_request(
            {"urgent": {"type": "noul", "instructions": "Urgent?"}}
        )
        response = await self._serving(self.manager).handle_request(request, None)
        self.assertEqual(response.status_code, 200, response.body[:400])
        scored = self.manager.requests[0]
        self.assertEqual(
            self.tokenizer.decode(scored.input_ids[0]),
            "<|im_start|>system\n"
            "Apply the criterion to the evidence. Choose exactly one listed option. "
            "Answer with its letter only.<|im_end|>\n"
            "<|im_start|>user\nEvidence:\nThe integration keeps failing.\n\n"
            "Question: Urgent?\nOptions:\nA) yes\nB) no<|im_end|>\n"
            "<|im_start|>assistant\n<think>\n\n</think>\n\n",
        )
        self.assertEqual(scored.token_ids_logprob[0], self.letter_ids[:2])

    async def test_each_question_type_uses_its_own_temperature(self):
        """The checkpoint calibrates choice, score and yes or no separately."""
        self.manager = self._manager(
            self._startlux({"choice": 0.9503, "score": 1.0108, "noul": 1.376})
        )
        request = _systemone_request(
            {
                "urgent": {"type": "noul", "instructions": "Urgent?"},
                "mood": {
                    "type": "score",
                    "instructions": "How bad?",
                    "criteria": ["calm", "annoyed"],
                },
            }
        )
        response = await self._serving(self.manager).handle_request(request, None)
        self.assertEqual(response.status_code, 200, response.body[:400])
        answers = json.loads(response.body)["answers"]
        noul_ids, score_ids = self.letter_ids[:2], self.letter_ids[:2]
        torch.testing.assert_close(
            torch.tensor(answers["urgent"]["noul"]),
            self._expected(noul_ids, 1.376)[0],
            check_dtype=False,
        )
        torch.testing.assert_close(
            torch.tensor(list(answers["mood"]["probabilities"].values())),
            self._expected(score_ids, 1.0108),
            check_dtype=False,
        )

    async def test_the_none_candidate_is_read_and_split_out(self):
        """The checkpoint reads an extra "None of the above" option and reports its share."""
        self.manager = self._manager(self._startlux())
        request = _systemone_request(
            {
                "team": {
                    "type": "choice",
                    "instructions": "Which team?",
                    "criteria": {"billing": "Payments", "technical": "Bugs"},
                }
            }
        )
        response = await self._serving(self.manager).handle_request(request, None)
        self.assertEqual(response.status_code, 200, response.body[:400])
        answer = json.loads(response.body)["answers"]["team"]
        read = self._expected(self.letter_ids[:3], 0.9503)
        listed = read[:2] / read[:2].sum()
        self.assertAlmostEqual(answer["none_probability"], float(read[2]), places=6)
        torch.testing.assert_close(
            torch.tensor(list(answer["probabilities"].values())),
            listed,
            check_dtype=False,
        )
        self.assertIn(answer["choice"], ("billing", "technical"))
        # The prompt labels the extra option like any other one.
        prompt = self.tokenizer.decode(self.manager.requests[0].input_ids[0])
        self.assertIn("C) None of the above", prompt)

    async def test_without_the_none_read_out_the_letters_are_the_listed_options(self):
        self.manager = self._manager(self._startlux())
        request = _systemone_request(
            {
                "team": {
                    "type": "choice",
                    "instructions": "Which team?",
                    "criteria": {"billing": "Payments", "technical": "Bugs"},
                }
            },
            none_check=False,
        )
        response = await self._serving(self.manager).handle_request(request, None)
        self.assertEqual(response.status_code, 200, response.body[:400])
        answer = json.loads(response.body)["answers"]["team"]
        self.assertNotIn("none_probability", answer)
        self.assertEqual(
            self.manager.requests[0].token_ids_logprob[0], self.letter_ids[:2]
        )
        torch.testing.assert_close(
            torch.tensor(list(answer["probabilities"].values())),
            self._expected(self.letter_ids[:2], 0.9503),
            check_dtype=False,
        )

    async def test_a_thought_request_is_refused_rather_than_ignored(self):
        """This route reads one answer and generates nothing, so it cannot think."""
        with self.assertRaises(ValidationError):
            _systemone_request(
                {"urgent": {"type": "noul", "instructions": "Urgent?"}},
                think_mode="auto",
            )

    async def test_a_choice_list_over_one_read_out_is_refused(self):
        """A longer list needs the checkpoint's own grouping rounds."""
        self.manager = self._manager(self._startlux())
        request = _systemone_request(
            {
                "pick": {
                    "type": "choice",
                    "instructions": "Pick one",
                    "criteria": {f"option {i}": None for i in range(26)},
                }
            }
        )
        response = await self._serving(self.manager).handle_request(request, None)
        self.assertEqual(response.status_code, 400)
        self.assertIn("longer choice list", json.loads(response.body)["message"])

    async def test_the_startlux_questions_yield_to_other_requests(self):
        """Encoding one question renders the whole state, so it must not run in one go."""
        self.manager = self._manager(self._startlux())
        events = []
        encoding_started = asyncio.Event()
        handler = self._serving(self.manager)
        original = handler._encode_startlux_question

        def recorded(*args, **kwargs):
            events.append("encode")
            encoding_started.set()
            return original(*args, **kwargs)

        async def other_request():
            await encoding_started.wait()
            for _ in range(3):
                events.append("other")
                await asyncio.sleep(0)

        handler._encode_startlux_question = recorded
        request = _systemone_request(
            {name: {"type": "noul", "instructions": "x"} for name in "abc"}
        )
        other = asyncio.create_task(other_request())
        response = await handler.handle_request(request, None)
        await asyncio.wait_for(other, timeout=5)
        self.assertEqual(response.status_code, 200, response.body[:300])
        self.assertEqual(events, ["encode", "other"] * 3)

    async def test_the_none_controls_are_refused_for_the_other_families(self):
        """A Clef or Kev checkpoint reads no none candidate, so accepting it would lie."""
        for config in ("joint_head_config", "pointer_head"):
            with self.subTest(config):
                manager = self._manager(None)
                setattr(
                    manager.model_config,
                    config,
                    {"system": "s", "prompt": "p", "options": "o"},
                )
                for field in ("allow_none", "none_check"):
                    with self.subTest(field):
                        request = _systemone_request(
                            {"q": {"type": "noul", "instructions": "x"}},
                            **{field: True},
                        )
                        response = await self._serving(manager).handle_request(
                            request, None
                        )
                        self.assertEqual(response.status_code, 400)
                        self.assertIn(field, json.loads(response.body)["message"])

    async def test_a_none_read_out_needs_a_startlux_checkpoint(self):
        manager = self._manager(None)
        request = _systemone_request(
            {"q": {"type": "noul", "instructions": "x"}}, none_check=False
        )
        response = await self._serving(manager).handle_request(request, None)
        self.assertEqual(response.status_code, 400)
        self.assertIn("lodestar", json.loads(response.body)["message"])


if __name__ == "__main__":
    unittest.main()
