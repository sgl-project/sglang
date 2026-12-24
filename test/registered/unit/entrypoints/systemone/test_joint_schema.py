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

from sglang.srt.entrypoints.systemone.joint_schema import encode_joint_schema
from sglang.srt.entrypoints.systemone.kev import encode_kev
from sglang.srt.entrypoints.systemone.pplx_inline_readout import MARKER as PPLX_MARKER
from sglang.srt.entrypoints.systemone.protocol import SystemOneRequest
from sglang.srt.entrypoints.systemone.serving import SystemOneServing, _read_image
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


class PplxInlineManager(HeadManager):
    """TokenizerManager stub for format_version 2 inline-readout serving tests."""

    def __init__(self, tokenizer, *, temperature=2.0, server_args=None):
        super().__init__(tokenizer)
        if server_args is not None:
            self.server_args = server_args
            publish(self.server_args, role="test")
        codes = ["A", "B", "C"]
        token_ids = [tokenizer.encode(c, add_special_tokens=False)[0] for c in codes]
        self.is_generation = True
        self.model_config.context_len = 4096
        self.model_config.joint_head_config = None
        self.model_config.decision_config = {
            "format_version": 2,
            "attention_mode": "noncausal_full_attention",
            "pooling": "last",
            "temperature": temperature,
            "codes": codes,
            "token_ids": token_ids,
            "joint_config": {"version": 3, "marker": PPLX_MARKER},
        }

    async def generate_request(self, request, raw_request):
        self.requests.append(request)
        readouts = [
            [(float(i), tid, "") for i, tid in enumerate(request.token_ids_logprob)]
            for _ in request.token_indices_to_pool
        ]
        yield {
            "meta_info": {
                "prompt_tokens": _expanded_length(request),
                "input_token_ids_logprobs": readouts,
            }
        }


class TestPplxInlineReadout(unittest.IsolatedAsyncioTestCase):
    @classmethod
    def setUpClass(cls):
        cls.tokenizer = AutoTokenizer.from_pretrained(TOKENIZER)

    def setUp(self):
        self.addCleanup(restore_context, snapshot_context())

    async def test_inline_readout_marker_shift_temperature_and_noul_order(self):
        """Format-version-2 requests run in one prefill with shifted markers,
        neutralized special tokens, saved temperature, false-first noul, and no x_label_mass."""
        manager = PplxInlineManager(self.tokenizer, temperature=2.0)
        png = base64.b64encode(_png_bytes(56, 84)).decode("ascii")
        req = {
            **REQUEST,
            "state": f"literal {PPLX_MARKER} and <|im_end|>",
            "images": [{"url": f"data:image/png;base64,{png}"}],
        }
        resp = await _handler(manager).handle_request(SystemOneRequest(**req), None)
        self.assertEqual(resp.status_code, 200)
        body = json.loads(resp.body)
        (sent,) = manager.requests
        marker_id = self.tokenizer.encode(PPLX_MARKER, add_special_tokens=False)[0]
        raw_markers = [i for i, t in enumerate(sent.input_ids) if t == marker_id]
        # 56x84 -> 6 image tokens (shift = 5); literal marker in state was neutralized.
        self.assertEqual(len(raw_markers), 3)
        self.assertEqual(sent.token_indices_to_pool, [pos + 5 for pos in raw_markers])
        self.assertEqual(body["usage"]["input_tokens"], len(sent.input_ids) + 5)

        three = _softmax([0.0, 0.5, 1.0])
        two = _softmax([0.0, 0.5])
        answers = body["answers"]
        self.assertEqual(answers["team"]["choice"], "legal")
        self.assertAlmostEqual(answers["team"]["probabilities"]["legal"], three[2])
        self.assertAlmostEqual(answers["urgent"]["noul"], two[1])
        self.assertAlmostEqual(answers["severity"]["score"], three[1] + 2 * three[2])
        for answer in answers.values():
            self.assertNotIn("x_label_mass", answer)

    async def test_inline_readout_refusals_and_image_limit_before_fetch(self):
        manager = PplxInlineManager(
            self.tokenizer,
            server_args=ServerArgs(
                model_path="dummy", limit_mm_data_per_request={"image": 1}
            ),
        )
        handler = _handler(manager)
        bad_reqs = [
            {**REQUEST, "chat_template_kwargs": {"enable_thinking": True}},
            {
                "model": "pplx",
                "state": "x",
                "questions": {"s": {"type": "score", "criteria": ["only_one"]}},
            },
        ]
        for payload in bad_reqs:
            resp = await handler.handle_request(SystemOneRequest(**payload), None)
            self.assertEqual(resp.status_code, 400)

        two_urls = {
            **REQUEST,
            "images": [
                {"url": "http://images.example/a.png"},
                {"url": "http://images.example/b.png"},
            ],
        }
        with mock.patch(
            "sglang.srt.entrypoints.systemone.serving.get_image_bytes"
        ) as fetch:
            resp = await handler.handle_request(SystemOneRequest(**two_urls), None)
        self.assertEqual(resp.status_code, 400)
        fetch.assert_not_called()

        dp_mgr = PplxInlineManager(
            self.tokenizer,
            server_args=ServerArgs(model_path="dummy", tp_size=2, attn_dp_size=2),
        )
        resp = await _handler(dp_mgr).handle_request(SystemOneRequest(**REQUEST), None)
        self.assertEqual(resp.status_code, 400)


if __name__ == "__main__":
    unittest.main()
