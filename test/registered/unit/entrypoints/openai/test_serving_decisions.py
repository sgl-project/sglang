"""Unit tests for /v1/decisions and /v1/systemone: request limits, prompt text, answer labels, and scoring."""

import asyncio
import json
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
        self.cached_tokens = None
        self.served_model_name = "served-model"

    def config_value(self, name):
        return None

    async def generate_request(self, request, raw_request):
        self.requests.append(request)
        request.normalize_batch_and_arguments()
        results = []
        for index, (ids, labels) in enumerate(
            zip(request.input_ids, request.token_ids_logprob)
        ):
            logprobs = [(self.logprobs[token].item(), token, None) for token in labels]
            meta = {"prompt_tokens": len(ids), "output_token_ids_logprobs": [logprobs]}
            if self.cached_tokens is not None:
                meta["cached_tokens"] = self.cached_tokens[index]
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


class ScoreCachedTokensTest(unittest.TestCase):
    """ScoreResult carries cached_tokens across multi-item and embedding paths."""

    def test_cached_tokens_propagate_across_score_result_paths(self):
        from sglang.srt.managers.tokenizer_manager_score_mixin import ScoreResult

        self.assertEqual(ScoreResult([[1.0]], 5, None, [[0.0]]).cached_tokens, 0)

        gen_manager = TokenizerManagerScoreMixin()
        gen_manager.is_generation = True
        multi_item = gen_manager._process_multi_item_scoring_results(
            results={
                "meta_info": {
                    "id": "multi-item",
                    "prompt_tokens": 50,
                    "cached_tokens": 25,
                    "input_token_ids_logprobs": [
                        [(0.0, 1, None), (0.0, 2, None)],
                        [(0.0, 1, None), (0.0, 2, None)],
                    ],
                }
            },
            items=["item"],
            label_token_ids=[[1, 2]],
            apply_softmax=False,
        )
        self.assertEqual(multi_item.cached_tokens, 25)

        ext_gen = gen_manager._process_multi_item_extraction_results(
            results={
                "meta_info": {
                    "id": "ext-gen",
                    "prompt_tokens": 60,
                    "cached_tokens": 30,
                    "input_token_ids_logprobs": [[(0.0, 1, None), (0.0, 2, None)]],
                }
            },
            per_item_anchor_counts=[1],
            apply_softmax=False,
            label_token_ids=[[1, 2]],
        )
        self.assertEqual(ext_gen.cached_tokens, 30)

        from sglang.srt.managers.io_struct import (
            BatchEmbeddingOutput,
            RequestOutputStats,
        )
        from sglang.srt.managers.tokenizer_manager import ReqState, TokenizerManager
        from sglang.srt.observability.req_time_stats import APIServerReqTimeStats
        from sglang.srt.runtime_context import get_context

        override = get_context().override_server_args(speculative_algorithm=None)
        override.install()
        self.addCleanup(override.restore)

        emb_manager = TokenizerManager.__new__(TokenizerManager)
        emb_manager.is_generation = False
        emb_manager._config_updates = []
        emb_manager.server_args = SimpleNamespace(weight_version="1")
        emb_manager.rid_to_state = {}
        emb_manager.enable_metrics = False
        emb_manager.enable_lora = False
        emb_manager.dump_requests_folder = ""
        emb_manager.crash_dump_folder = ""

        def _stats(prompt_tokens: int, cached_tokens: int) -> RequestOutputStats:
            return RequestOutputStats(
                prompt_tokens=prompt_tokens,
                cached_tokens=cached_tokens,
                cached_tokens_details=None,
                retraction_count=0,
                image_tokens=0,
                audio_tokens=0,
                video_tokens=0,
                time_stats=None,
            )

        def _receive_embedding_batch(rids, embeddings, stats_list):
            states = []
            for rid in rids:
                obj = SimpleNamespace(
                    rid=rid,
                    stream=False,
                    return_logprob=False,
                    lora_path=None,
                    log_metrics=False,
                )
                state = ReqState(
                    out_list=[],
                    finished=False,
                    event=asyncio.Event(),
                    obj=obj,
                    time_stats=APIServerReqTimeStats(),
                )
                emb_manager.rid_to_state[rid] = state
                states.append(state)
            batch = BatchEmbeddingOutput(
                rids=rids,
                http_worker_ipcs=[None] * len(rids),
                finished_reasons=[{"type": "length"}] * len(rids),
                embeddings=embeddings,
                request_stats=stats_list,
                placeholder_tokens_idx=None,
                placeholder_tokens_val=None,
            )
            asyncio.run(emb_manager._handle_batch_output(batch))
            self.assertEqual(emb_manager.rid_to_state, {})
            return [state.out_list[0] for state in states]

        ext_outputs = _receive_embedding_batch(
            ["ext-emb"], [[[0.2, 0.8]]], [_stats(20, 14)]
        )
        ext_emb = emb_manager._process_multi_item_extraction_results(
            results=ext_outputs[0],
            per_item_anchor_counts=[1],
            apply_softmax=False,
        )
        self.assertEqual(ext_emb.cached_tokens, 14)

        multi_emb_outputs = _receive_embedding_batch(
            ["multi-emb"], [[[0.1, 0.9], [0.2, 0.8]]], [_stats(30, 12)]
        )
        multi_emb = emb_manager._process_multi_item_scoring_results(
            results=multi_emb_outputs[0],
            items=["item"],
            label_token_ids=None,
            apply_softmax=False,
        )
        self.assertEqual(multi_emb.cached_tokens, 12)

        single_outputs = _receive_embedding_batch(
            ["emb-0", "emb-1", "emb-cold"],
            [[0.3, 0.7], [0.6, 0.4], [0.5, 0.5]],
            [_stats(20, 4), _stats(20, 6), _stats(20, 0)],
        )
        single_emb = emb_manager._process_single_item_scoring_results(
            results=single_outputs,
            label_token_ids=None,
            apply_softmax=False,
        )
        self.assertEqual(single_emb.cached_tokens, 10)


class TestDecisions(unittest.IsolatedAsyncioTestCase):
    @classmethod
    def setUpClass(cls):
        cls.tokenizer = AutoTokenizer.from_pretrained(TOKENIZER)

    def setUp(self):
        self.addCleanup(restore_context, snapshot_context())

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

    async def test_cache_salt_is_forwarded_and_unknown_fields_are_refused(self):
        from pydantic import ValidationError

        questions = {
            "delivered": _question("yes_no"),
            "urgent": _question("yes_no"),
        }
        salted = _request(
            "The parcel was left at the front door.",
            questions,
            cache_salt="org-1234",
        )
        unsalted = _request("The parcel was left at the front door.", questions)
        self.assertEqual(salted.cache_salt, "org-1234")
        self.assertIsNone(unsalted.cache_salt)
        with self.assertRaises(ValidationError):
            _request("x", {"delivered": _question("yes_no")}, not_a_real_field=1)

        manager = ScoringManager(self.tokenizer)
        handler = _handler(manager)
        salted_response = await handler.handle_request(salted, None)
        unsalted_response = await handler.handle_request(unsalted, None)
        self.assertEqual(salted_response.status_code, 200)
        self.assertEqual(unsalted_response.status_code, 200)
        self.assertEqual(manager.requests[0].cache_salt, ["org-1234", "org-1234"])
        self.assertIsNone(manager.requests[1].cache_salt)

        non_gen = ScoringManager(self.tokenizer, is_generation=False)
        with self.assertRaises(ValueError):
            await non_gen.score_request(
                query="q",
                items=["a"],
                cache_salt="org-1234",
            )

    async def test_usage_reports_cached_tokens_only_with_cache_report(self):
        questions = {
            "delivered": _question("yes_no"),
            "urgent": _question("yes_no"),
        }
        request = _request("The parcel was left at the front door.", questions)
        cases = (
            ("report on with hits", True, [0, 32], 32),
            ("report on without meta key", True, None, 0),
            ("report off", False, [0, 32], None),
        )
        for label, enable_cache_report, cached_tokens, expected_cached in cases:
            with self.subTest(label):
                manager = ScoringManager(
                    self.tokenizer, enable_cache_report=enable_cache_report
                )
                manager.cached_tokens = cached_tokens
                response = await _handler(manager).handle_request(request, None)
                self.assertEqual(response.status_code, 200)
                usage = json.loads(response.body)["usage"]
                self.assertEqual(usage["completion_tokens"], 0)
                self.assertEqual(usage["total_tokens"], usage["prompt_tokens"])
                self.assertEqual(
                    usage["completion_tokens_details"], {"reasoning_tokens": 0}
                )
                if expected_cached is None:
                    self.assertNotIn("prompt_tokens_details", usage)
                else:
                    self.assertEqual(
                        usage["prompt_tokens_details"],
                        {"cached_tokens": expected_cached},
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


if __name__ == "__main__":
    unittest.main()
