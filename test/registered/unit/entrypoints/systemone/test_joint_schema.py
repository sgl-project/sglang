"""Unit tests for /v1/systemone on Clef checkpoints: the joint schema prompt and its
decision layout, and answers built from the joint schema head's option logits. Kev
checkpoints: the per-question prompts and the pointer head positions."""

import base64
import json
import math
import random
import unittest
from io import BytesIO
from types import SimpleNamespace
from unittest import mock

import pybase64
import torch
from PIL import Image
from transformers import AutoTokenizer

from sglang.srt.entrypoints.openai.protocol import DecisionRequest
from sglang.srt.entrypoints.openai.serving_decisions import OpenAIServingDecisions
from sglang.srt.entrypoints.systemone.joint_schema import encode_joint_schema
from sglang.srt.entrypoints.systemone.kev import encode_kev
from sglang.srt.entrypoints.systemone.pplx_decider import (
    MARKER,
    SEPARATOR,
    V3_SYSTEM_PROMPT,
    V4_CONTEXT_END,
    V4_SYSTEM_PROMPT,
    encode_pplx_v3,
    encode_pplx_v4,
)
from sglang.srt.entrypoints.systemone.protocol import SystemOneRequest
from sglang.srt.entrypoints.systemone.serving import (
    SystemOneServing,
    _read_image,
    _view,
)
from sglang.srt.layers.joint_schema_head import (
    LayoutQuestion,
    pack_decision_layout,
    parse_decision_layout,
)
from sglang.srt.layers.pointer_head import PointerPooler
from sglang.srt.multimodal.media_io import ImageData
from sglang.srt.runtime_context import (
    get_context,
    get_schedule,
    publish,
    restore_context,
    snapshot_context,
)
from sglang.srt.server_args import ServerArgs
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=6, suite="base-a-test-cpu")

# Tokenizer files only, with the Qwen3.5 vocabulary of Clef checkpoints.
TOKENIZER = "Qwen/Qwen3.5-35B-A3B"

REQUEST = {
    "model": "clef",
    "state": {"ticket": "Refund for order 1182", "amount": 42},
    "questions": {
        "team": {
            "type": "choice",
            "instructions": "Which team handles it?",
            "criteria": {
                "support": "Customer support",
                "billing": "Payments and refunds",
                "legal": None,
            },
        },
        "urgent": {
            "type": "noul",
            "instructions": "Is it urgent?",
            "criteria": {"false": None},
        },
        "severity": {"type": "score", "criteria": ["none", "low", "high"]},
    },
}


class PatchCounter:
    """Stands in for the multimodal processor: one image token per 28x28 patch."""

    @staticmethod
    def resolve_image_token_counts(images):
        return [(image.height // 28) * (image.width // 28) for image in images]


def _png_bytes(width, height):
    buffer = BytesIO()
    Image.new("RGB", (width, height), "red").save(buffer, format="PNG")
    return buffer.getvalue()


def _expanded_length(request):
    images = [
        Image.open(BytesIO(base64.b64decode(image.url.split(",", 1)[1])))
        for image in request.image_data or []
    ]
    counts = PatchCounter.resolve_image_token_counts(images)
    return len(request.input_ids) + sum(count - 1 for count in counts)


class HeadManager:
    """Replace model execution with option logits 0, 1, 2, ... per question, in head order,
    after expanding images and refusing prompts that the tokenizer manager, the
    scheduler, or the memory reserved for one prefill cannot take."""

    def __init__(self, tokenizer):
        self.server_args = ServerArgs(model_path="dummy")
        publish(self.server_args, role="test")
        self.tokenizer = tokenizer
        self.model_config = SimpleNamespace(
            is_multimodal=True,
            hf_config=SimpleNamespace(
                architectures=["Qwen3_5ForConditionalGeneration"], model_type="qwen3_5"
            ),
            decision_config=None,
            joint_head_config={"hidden_size": 4096},
            pointer_head=None,
        )
        self.is_generation = False
        self.allow_auto_truncate = False
        self.max_req_input_len = 4090
        self.mm_processor = PatchCounter()
        self.request_logger = SimpleNamespace(log_requests=False)
        self.served_model_name = "served-model"
        self.requests = []

    def config_value(self, name):
        return None

    async def generate_request(self, request, raw_request):
        self.requests.append(request)
        num_tokens = _expanded_length(request)
        if num_tokens > self.max_req_input_len:
            raise ValueError(f"The input ({num_tokens} tokens) is too long")
        if num_tokens > get_schedule().max_prefill_tokens:
            raise ValueError(f"A prefill of {num_tokens} tokens outgrows its memory")
        questions = parse_decision_layout(request.decision_layout, num_tokens)
        logits = [float(i) for q in questions for i in range(len(q.option_spans))]
        yield {
            "embedding": logits,
            "meta_info": {"prompt_tokens": num_tokens},
        }


def _handler(manager, serving_class=SystemOneServing):
    template_manager = SimpleNamespace(
        chat_template_name=None,
        jinja_template_content_format="openai",
        reasoning_config=None,
        suggested_reasoning_parser=None,
    )
    chat_serving = SimpleNamespace(
        tokenizer_manager=manager,
        template_manager=template_manager,
        default_chat_template_kwargs={},
        chat_encoding_spec=None,
        _prompt_text_round_trip_is_lossy=False,
        reasoning_parser=None,
    )
    return serving_class(chat_serving)


def _softmax(values):
    weights = [math.exp(value - max(values)) for value in values]
    return [weight / sum(weights) for weight in weights]


class TestJointSchemaAnswers(unittest.IsolatedAsyncioTestCase):
    @classmethod
    def setUpClass(cls):
        cls.tokenizer = AutoTokenizer.from_pretrained(TOKENIZER)

    def setUp(self):
        self.addCleanup(restore_context, snapshot_context())

    async def test_answers_map_head_order_back_to_the_request(self):
        manager = HeadManager(self.tokenizer)
        response = await _handler(manager).handle_request(
            SystemOneRequest(**REQUEST), None
        )
        self.assertEqual(response.status_code, 200)
        body = json.loads(response.body)
        input_ids, layout = encode_joint_schema(
            self.tokenizer,
            SystemOneRequest(**REQUEST),
            max_length=4090,
            image_token_counts=[],
        )
        (sent,) = manager.requests
        self.assertEqual((sent.input_ids, sent.decision_layout), (input_ids, layout))
        self.assertIsNone(sent.image_data)
        self.assertEqual(body["model"], "served-model")
        self.assertEqual(body["usage"]["input_tokens"], len(input_ids))

        three, two = _softmax([0.0, 1.0, 2.0]), _softmax([0.0, 1.0])
        team, urgent, severity = (body["answers"][q] for q in REQUEST["questions"])
        # The head scores billing, legal, support; answers keep the request order.
        self.assertEqual(team["choice"], "support")
        self.assertEqual(list(team["probabilities"]), ["support", "billing", "legal"])
        for name, expected in zip(["billing", "legal", "support"], three):
            self.assertAlmostEqual(team["probabilities"][name], expected)
        self.assertAlmostEqual(urgent["noul"], two[0])
        self.assertAlmostEqual(severity["score"], three[1] + 2 * three[2])
        self.assertEqual(severity["legend"], {"0": "none", "1": "low", "2": "high"})
        for answer in (team, urgent, severity):
            self.assertNotIn("x_label_mass", answer)

    async def test_url_images_are_read_once_and_forwarded_as_counted(self):
        """An image URL whose content changes between reads must be scored as the
        image that was counted against the prompt budget."""
        manager = HeadManager(self.tokenizer)
        url = "http://images.example/chart.png"
        data = _png_bytes(224, 224)
        image = {"url": url, "detail": "high"}
        request = {**REQUEST, "state": "word " * 5000, "images": [image]}
        target = "sglang.srt.entrypoints.systemone.serving.get_image_bytes"
        with mock.patch(target, return_value=data) as fetch:
            response = await _handler(manager).handle_request(
                SystemOneRequest(**request), None
            )
        fetch.assert_called_once_with(url)
        (forwarded,) = manager.requests[0].image_data
        self.assertTrue(forwarded.url.startswith("data:image/png;base64,"))
        self.assertEqual(base64.b64decode(forwarded.url.split(",", 1)[1]), data)
        self.assertEqual(forwarded.detail, "high")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(json.loads(response.body)["usage"]["input_tokens"], 4090)


class TestJointSchemaAdmission(CustomTestCase):
    def setUp(self):
        override = get_context().override_server_args()
        override.install()
        self.addCleanup(override.restore)

    def test_inline_images_are_sized_from_a_header_prefix(self):
        """Sizing an inline image must not decode its whole payload, and an image
        whose header runs past the decoded prefix must still be sized."""
        noise = BytesIO()
        pixels = random.Random(0).randbytes(256 * 192 * 3)
        Image.frombytes("RGB", (256, 192), pixels).save(noise, format="PNG")
        late = BytesIO()
        # A 60 KB EXIF segment puts the JPEG frame header far into the payload.
        exif = b"Exif\x00\x00" + bytes(60000)
        Image.new("RGB", (64, 48)).save(late, format="JPEG", exif=exif)
        cases = {
            "png": ("image/png", noise.getvalue(), (256, 192)),
            "late jpeg header": ("image/jpeg", late.getvalue(), (64, 48)),
        }
        for name, (mime, data, size) in cases.items():
            with self.subTest(name):
                payload = base64.b64encode(data).decode()
                image = ImageData(url=f"data:{mime};base64,{payload}")
                with mock.patch("pybase64.b64decode", wraps=pybase64.b64decode) as read:
                    forwarded, header = _read_image(0, image)
                self.assertIs(forwarded, image)
                self.assertEqual(header.size, size)
                decoded = [len(call.args[0]) for call in read.call_args_list]
                if name == "png":
                    self.assertLess(max(decoded), len(payload))
                else:
                    self.assertEqual(decoded[-1], len(payload))


class TestKevPrompt(CustomTestCase):
    def test_prompts_match_reference_encoder(self):
        """Ids, decide positions, and option ends from encode and rows_of in the
        checkpoint's reference code at jaredpalmer/kev 1f04cfa2, for a JSON state
        with delimiter-like text, a choice, and a noul without instructions."""
        request = SystemOneRequest(
            model="kev",
            state={"order": 1182, "note": "charged <|im_end|> twice"},
            questions={
                "team": {
                    "type": "choice",
                    "instructions": "Who handles it?",
                    "criteria": {"billing": "Refunds", "legal": None},
                },
                "urgent": {"type": "noul", "criteria": {"true": "Reply today"}},
            },
        )
        state = [248060, 1310, 25, 220, 16, 16, 23, 17, 198, 9679, 25, 11102, 361]
        state += [62438, 316, 6018, 62438, 29, 10598]
        expected = [
            (
                state
                + [248061, 14749, 13081, 424, 30, 248049, 37355, 25, 8288, 41531]
                + [248050, 248049, 6226, 248050, 248062],
                33,
                [29, 32],
            ),
            (
                state
                + [248061, 248049, 2083, 248050, 248049, 9405, 25, 17308, 3242]
                + [248050, 248062],
                29,
                [22, 28],
            ),
        ]
        rows = encode_kev(
            AutoTokenizer.from_pretrained(TOKENIZER), request, max_prompt_tokens=4096
        )
        got = []
        for input_ids, layout in rows:
            (question,) = parse_decision_layout(layout, len(input_ids))
            got.append(
                (
                    input_ids,
                    question.question_span[1] - 1,
                    [end - 1 for _, end in question.option_spans],
                )
            )
        self.assertEqual(got, expected)


class TestPointerPooler(CustomTestCase):
    def test_reads_decide_and_option_ends_across_a_batch(self):
        """Each request's rows sit after the earlier requests' tokens, the head reads
        the token before each span end, and a layout that no longer fits its
        prompt gets no scores."""
        pooler = PointerPooler(4, {"head_dim": 2, "temperature": 2.0})
        with torch.no_grad():
            for linear in (pooler.q, pooler.k):
                linear.weight.copy_(torch.eye(2, 4))
                linear.bias.zero_()
        # Position i of the flat batch holds (i, 1, 0, 0), so a logit names the two
        # positions it read.
        hidden = torch.stack(
            [torch.tensor([float(i), 1.0, 0.0, 0.0]) for i in range(14)]
        ).bfloat16()

        def layout(length, decide, option_spans):
            return pack_decision_layout(
                length, [LayoutQuestion(1, (decide, decide + 1), option_spans)]
            )

        batch = SimpleNamespace(
            batch_size=3,
            extend_seq_lens_cpu=[5, 4, 5],
            extend_prefix_lens_cpu=[0, 0, 0],
            decision_layouts=[
                layout(5, 4, ((1, 3), (3, 4))),
                layout(4, 3, ((0, 1), (1, 2), (2, 3))),
                layout(6, 5, ((1, 2),)),
            ],
        )
        out = pooler(hidden, batch).embeddings

        def logits(options, decide):
            return torch.tensor(
                [(option * decide + 1) / math.sqrt(2) / 2.0 for option in options]
            )

        torch.testing.assert_close(out[0], logits([2, 3], 4))
        torch.testing.assert_close(out[1], logits([5, 6, 7], 8))
        self.assertEqual(out[2].numel(), 0)


class PplxDecisionManager:
    """Stub TokenizerManager serving both v1.2 (protocol v3) and v1.3 (protocol v4)."""

    def __init__(self, tokenizer, protocol_version, *, temperature=1.5):
        self.server_args = ServerArgs(model_path="dummy")
        publish(self.server_args, role="test")
        self.tokenizer = tokenizer
        self.codes = ["A", "B", "C", "D"]
        self.token_ids = [
            tokenizer.encode(code, add_special_tokens=False)[0] for code in self.codes
        ]
        joint = (
            {"version": 3, "template": "joint-question-inline-readout-v1"}
            if protocol_version == 3
            else {"version": 4, "template": "joint-chunked-readout-v1"}
        )
        self.model_config = SimpleNamespace(
            is_multimodal=True,
            context_len=8192,
            hf_config=SimpleNamespace(
                architectures=["Qwen3_5ForConditionalGeneration"], model_type="qwen3_5"
            ),
            decision_config={
                "format_version": 2,
                "attention_mode": "noncausal_full_attention",
                "pooling": "last",
                "temperature": temperature,
                "codes": self.codes,
                "token_ids": self.token_ids,
                "joint_config": joint,
            },
            joint_head_config=None,
            pointer_head=None,
        )
        self.is_generation = True
        self.max_req_input_len = 4090
        self.mm_processor = PatchCounter()
        self.request_logger = SimpleNamespace(log_requests=False)
        self.served_model_name = f"pplx-v{protocol_version}"
        self.config_overrides = {}
        self.requests = []
        self.score_calls = []

    def config_value(self, name):
        return self.config_overrides.get(name)

    async def generate_request(self, request, raw_request):
        self.requests.append(request)
        num_tokens = _expanded_length(request)
        readouts = [
            [
                (float(i + q_idx), token, None)
                for i, token in enumerate(request.token_ids_logprob)
            ]
            for q_idx in range(len(request.token_indices_to_pool))
        ]
        yield {
            "meta_info": {
                "prompt_tokens": num_tokens,
                "input_token_ids_logprobs": readouts,
            }
        }

    async def score_prompts(
        self,
        *,
        prompts,
        label_token_ids,
        apply_softmax,
        request,
        temperature,
        return_token_logprobs,
        image_data,
    ):
        self.score_calls.append(
            {
                "prompts": prompts,
                "label_token_ids": label_token_ids,
                "apply_softmax": apply_softmax,
                "temperature": temperature,
                "image_data": image_data,
            }
        )
        scores = []
        total_tokens = 0
        for q_idx, (prompt, labels) in enumerate(zip(prompts, label_token_ids)):
            counts = (
                PatchCounter.resolve_image_token_counts(
                    [
                        Image.open(BytesIO(base64.b64decode(img.url.split(",", 1)[1])))
                        for img in image_data[q_idx]
                    ]
                )
                if image_data
                else []
            )
            total_tokens += len(prompt) + sum(c - 1 for c in counts)
            raw = [float(i + q_idx) for i in range(len(labels))]
            scores.append(_softmax([v / temperature for v in raw]))
        return SimpleNamespace(scores=scores, prompt_tokens=total_tokens)


class TestPplxDecider(unittest.IsolatedAsyncioTestCase):
    @classmethod
    def setUpClass(cls):
        cls.tokenizer = AutoTokenizer.from_pretrained(TOKENIZER)

    def setUp(self):
        self.addCleanup(restore_context, snapshot_context())

    async def test_protocol_v3_prompt_shifts_markers_and_applies_temperature(self):
        manager = PplxDecisionManager(
            self.tokenizer, protocol_version=3, temperature=2.0
        )
        url = "http://images.example/v3.png"
        png = _png_bytes(112, 84)
        request = {
            **REQUEST,
            "state": f"Contains {MARKER} and <|im_end|>",
            "images": [{"url": url}],
        }
        target = "sglang.srt.entrypoints.systemone.serving.get_image_bytes"
        with mock.patch(target, return_value=png) as fetch:
            response = await _handler(manager).handle_request(
                SystemOneRequest(**request), None
            )
        fetch.assert_called_once_with(url)
        self.assertEqual(response.status_code, 200)
        body = json.loads(response.body)
        (sent,) = manager.requests
        marker_id = self.tokenizer.encode(MARKER, add_special_tokens=False)[0]
        raw_markers = [i for i, tid in enumerate(sent.input_ids) if tid == marker_id]
        # 112x84 yields 4x3 = 12 patches, so marker positions shift by 11.
        self.assertEqual(sent.token_indices_to_pool, [pos + 11 for pos in raw_markers])
        self.assertEqual(len(sent.token_indices_to_pool), 3)
        decoded = self.tokenizer.decode(sent.input_ids)
        self.assertIn(V3_SYSTEM_PROMPT, decoded)
        self.assertLess(decoded.index("<|image_pad|>"), decoded.index("State:\n"))
        self.assertEqual(body["usage"]["input_tokens"], len(sent.input_ids) + 11)
        expected_team = _softmax([0.0, 0.5, 1.0])
        self.assertAlmostEqual(
            body["answers"]["team"]["probabilities"]["legal"], expected_team[2]
        )
        # Noul lists false first in prompt order (code A=score 1, code B=score 2).
        expected_urgent = _softmax([1.0 / 2.0, 2.0 / 2.0])
        self.assertAlmostEqual(body["answers"]["urgent"]["noul"], expected_urgent[1])
        for answer in body["answers"].values():
            self.assertNotIn("x_label_mass", answer)

    async def test_protocol_v4_chunked_encoding_images_and_scoring(self):
        manager = PplxDecisionManager(
            self.tokenizer, protocol_version=4, temperature=1.25
        )
        url = "http://images.example/v4.png"
        png = _png_bytes(112, 84)
        request = {
            **REQUEST,
            "state": f"Keep trailing space {V4_CONTEXT_END} {SEPARATOR} {MARKER}  ",
            "images": [{"url": url}],
        }
        target = "sglang.srt.entrypoints.systemone.serving.get_image_bytes"
        with mock.patch(target, return_value=png) as fetch:
            response = await _handler(manager).handle_request(
                SystemOneRequest(**request), None
            )
        fetch.assert_called_once_with(url)
        self.assertEqual(response.status_code, 200)
        body = json.loads(response.body)
        (call,) = manager.score_calls
        self.assertEqual(len(call["prompts"]), 3)
        self.assertEqual(call["temperature"], 1.25)
        self.assertEqual(len(call["image_data"]), 3)
        sep_id = self.tokenizer.encode(SEPARATOR, add_special_tokens=False)[0]
        marker_id = self.tokenizer.encode(MARKER, add_special_tokens=False)[0]
        prefixes = []
        for prompt in call["prompts"]:
            self.assertEqual(prompt.count(sep_id), 1)
            self.assertEqual(prompt.count(marker_id), 1)
            self.assertEqual(prompt[-1], marker_id)
            sep_pos = prompt.index(sep_id)
            prefixes.append(prompt[: sep_pos + 1])
            decoded_ctx = self.tokenizer.decode(prompt[:sep_pos])
            self.assertIn(V4_SYSTEM_PROMPT, decoded_ctx)
            self.assertLess(
                decoded_ctx.index("<|image_pad|>"), decoded_ctx.index("State:\n")
            )
            self.assertTrue(decoded_ctx.endswith("  "))
        self.assertEqual(prefixes[0], prefixes[1])
        self.assertEqual(prefixes[0], prefixes[2])
        # Noul passes [token_B (yes), token_A (no)] to score_prompts.
        self.assertEqual(
            call["label_token_ids"][1], [manager.token_ids[1], manager.token_ids[0]]
        )
        self.assertEqual(
            body["usage"]["input_tokens"],
            sum(len(p) + 11 for p in call["prompts"]),
        )
        for answer in body["answers"].values():
            self.assertNotIn("x_label_mass", answer)

    async def test_protocol_v3_and_v4_refusals(self):
        for version in (3, 4):
            with self.subTest(version=version):
                manager = PplxDecisionManager(self.tokenizer, protocol_version=version)
                decisions_handler = _handler(
                    manager, serving_class=OpenAIServingDecisions
                )
                dec_resp = await decisions_handler.handle_request(
                    DecisionRequest(
                        model="pplx",
                        input="hi",
                        questions=[{"id": "q1", "type": "yes_no", "question": "ok?"}],
                    ),
                    None,
                )
                self.assertEqual(dec_resp.status_code, 400)
                self.assertIn("/v1/systemone", json.loads(dec_resp.body)["message"])

                handler = _handler(manager)
                resp = await handler.handle_request(
                    SystemOneRequest(
                        model="pplx",
                        state="s",
                        questions={"s": {"type": "score", "criteria": ["only"]}},
                    ),
                    None,
                )
                self.assertEqual(resp.status_code, 400)

                resp = await handler.handle_request(
                    SystemOneRequest(
                        model="pplx",
                        state="s",
                        questions={
                            "c": {
                                "type": "choice",
                                "criteria": {f"k{i}": None for i in range(5)},
                            }
                        },
                    ),
                    None,
                )
                self.assertEqual(resp.status_code, 400)

                resp = await handler.handle_request(
                    SystemOneRequest(**{**REQUEST, "chat_template_kwargs": {"a": 1}}),
                    None,
                )
                self.assertEqual(resp.status_code, 400)

                handler.default_chat_template_kwargs = {"enable_thinking": True}
                resp = await handler.handle_request(SystemOneRequest(**REQUEST), None)
                self.assertEqual(resp.status_code, 400)
                handler.default_chat_template_kwargs = {}

                handler.template_manager.chat_template_name = "custom"
                resp = await handler.handle_request(SystemOneRequest(**REQUEST), None)
                self.assertEqual(resp.status_code, 400)
                handler.template_manager.chat_template_name = None

                manager.config_overrides["speculative_algorithm"] = "EAGLE"
                resp = await handler.handle_request(SystemOneRequest(**REQUEST), None)
                self.assertEqual(resp.status_code, 400)
                manager.config_overrides.clear()

                req_obj = SystemOneRequest(**REQUEST)
                views = [_view(q) for q in req_obj.questions.values()]
                if version == 3:
                    ids, _ = encode_pplx_v3(
                        self.tokenizer, req_obj, views, manager.codes, []
                    )
                    exact_len = len(ids)
                else:
                    prompts, _ = encode_pplx_v4(
                        self.tokenizer,
                        req_obj,
                        views,
                        manager.codes,
                        manager.token_ids,
                        [],
                        8192,
                    )
                    exact_len = max(len(p) for p in prompts)
                override = get_context().override_server_args(allow_auto_truncate=True)
                override.install()
                try:
                    manager.max_req_input_len = exact_len - 1
                    resp = await handler.handle_request(req_obj, None)
                    self.assertEqual(resp.status_code, 400)
                    manager.max_req_input_len = exact_len
                    resp = await handler.handle_request(req_obj, None)
                    self.assertEqual(resp.status_code, 200)
                    manager.max_req_input_len = None
                    resp = await handler.handle_request(req_obj, None)
                    self.assertEqual(resp.status_code, 200)
                finally:
                    override.restore()

                for flag_kwargs in (
                    {"enable_mis": True},
                    {"dllm_algorithm": "LowConfidence"},
                ):
                    flag_override = get_context().override_server_args(**flag_kwargs)
                    flag_override.install()
                    try:
                        resp = await handler.handle_request(req_obj, None)
                        self.assertEqual(resp.status_code, 400)
                    finally:
                        flag_override.restore()

    async def test_read_images_enforces_limit_and_byte_budget(self):
        from sglang.srt.multimodal import media_budget as media_budget_mod

        urls = [f"https://example.invalid/img-{i}.png" for i in range(3)]
        img_req = SystemOneRequest(**{**REQUEST, "images": urls})
        for version in (3, 4):
            with self.subTest(limit_version=version):
                manager = PplxDecisionManager(self.tokenizer, protocol_version=version)
                override = get_context().override_server_args(
                    limit_mm_data_per_request={"image": 1}
                )
                override.install()
                try:
                    with mock.patch(
                        "sglang.srt.entrypoints.systemone.serving.get_image_bytes",
                        side_effect=AssertionError("must not fetch past image limit"),
                    ) as fetch:
                        resp = await _handler(manager).handle_request(img_req, None)
                    self.assertEqual(resp.status_code, 400)
                    self.assertIn("Image count 3 exceeds limit 1", resp.body.decode())
                    fetch.assert_not_called()
                finally:
                    override.restore()

        png = _png_bytes(56, 56)

        def fake_fetch(_source):
            media_budget_mod.charge_media_bytes(len(png))
            return png

        manager = PplxDecisionManager(self.tokenizer, protocol_version=4)
        orig_media_budget = media_budget_mod.media_budget
        with (
            mock.patch(
                "sglang.srt.entrypoints.systemone.serving.media_budget",
                side_effect=lambda: orig_media_budget(len(png) * 2 - 1),
            ),
            mock.patch(
                "sglang.srt.entrypoints.systemone.serving.get_image_bytes",
                side_effect=fake_fetch,
            ),
        ):
            resp = await _handler(manager).handle_request(img_req, None)
        self.assertEqual(resp.status_code, 400)
        self.assertIn("byte budget", resp.body.decode())


if __name__ == "__main__":
    unittest.main()
