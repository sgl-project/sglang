"""Unit tests for /v1/systemone on Clef checkpoints: the joint schema prompt and its
decision layout, and answers built from the joint schema head's option logits. Kev
checkpoints: the per-question prompts and the pointer head positions."""

import base64
import json
import math
import random
import sys
import tempfile
import unittest
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import pybase64
import torch
from PIL import Image
from safetensors.torch import load_file, save_file
from transformers import AutoTokenizer, Qwen2VLImageProcessor

from sglang.srt.configs.load_config import LoadConfig
from sglang.srt.configs.model_config import ModelConfig, load_joint_head_config
from sglang.srt.entrypoints import http_server
from sglang.srt.entrypoints.systemone.joint_schema import encode_joint_schema
from sglang.srt.entrypoints.systemone.kev import encode_kev
from sglang.srt.entrypoints.systemone.pplx_inline_readout import MARKER as PPLX_MARKER
from sglang.srt.entrypoints.systemone.protocol import SystemOneRequest
from sglang.srt.entrypoints.systemone.serving import SystemOneServing, _read_image
from sglang.srt.layers.joint_schema_head import (
    JointSchemaHead,
    JointSchemaPooler,
    LayoutQuestion,
    pack_decision_layout,
    parse_decision_layout,
)
from sglang.srt.layers.pointer_head import PointerPooler
from sglang.srt.model_executor.model_runner_components import weight_updater
from sglang.srt.model_executor.model_runner_components.weight_updater import (
    WeightUpdater,
)
from sglang.srt.models.qwen3_vl import Qwen3VLForConditionalGeneration
from sglang.srt.models.qwen4_exp import Qwen4ExpForConditionalGeneration
from sglang.srt.multimodal.media_io import ImageData
from sglang.srt.multimodal.processors.base_processor import BaseMultimodalProcessor
from sglang.srt.multimodal.serving_preprocessing import resolve_hf_image_token_counts
from sglang.srt.multimodal.token_space_mm_process.serving_processor import (
    TokenSpaceSGLangProcessor,
)
from sglang.srt.runtime_context import (
    SpawnRanks,
    get_context,
    get_model,
    get_schedule,
    override_platform,
    publish,
    restore_context,
    snapshot_context,
)
from sglang.srt.server_args import ServerArgs
from sglang.srt.weight_sync.tensor_bucket import FlattenedTensorBucket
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


_QWEN4_CLEF_CONFIG = {
    "architectures": ["Qwen4MoeForConditionalGeneration"],
    "image_token_id": 248056,
    "language_model_only": False,
    "model_type": "qwen4_moe",
    "text_config": {
        "bos_token_id": 248044,
        "dtype": "bfloat16",
        "eos_token_id": 248044,
        "full_attention_interval": 4,
        "hc_count": 4,
        "hc_lowrank": 256,
        "head_dim": 256,
        "heads_per_ngram": 8,
        "hidden_size": 2048,
        "indexer_budget": 2048,
        "indexer_compress_ratio": 4,
        "indexer_head_dim": 128,
        "indexer_kv_heads": 1,
        "indexer_n_heads": 4,
        "layer_types": [
            "linear_attention",
            "linear_attention",
            "linear_attention",
            "full_attention",
        ],
        "make_ngram_vocab_size_divisible_by": 512,
        "model_type": "qwen4_moe_text",
        "moe_intermediate_size": 512,
        "mtp_num_hidden_layers": 1,
        "ngram_size": 3,
        "ngram_vocab_size_base": 10000000,
        "num_attention_heads": 16,
        "num_experts": 256,
        "num_experts_per_tok": 8,
        "num_hidden_layers": 4,
        "num_key_value_heads": 2,
        "ple_embed_dim": 2048,
        "ple_layer_ids": [2],
        "rope_parameters": {
            "mrope_interleaved": True,
            "mrope_section": [11, 11, 10],
            "partial_rotary_factor": 0.25,
            "rope_theta": 10000000,
            "rope_type": "default",
        },
        "shared_expert_intermediate_size": 512,
        "split_ngram_parts": 128,
        "vocab_size": 248320,
    },
    "tie_word_embeddings": False,
    "video_token_id": 248057,
    "vision_config": {
        "depth": 27,
        "hidden_size": 1152,
        "model_type": "qwen4_moe_vision",
        "num_heads": 16,
        "out_hidden_size": 2048,
    },
    "vision_end_token_id": 248054,
    "vision_start_token_id": 248053,
}

_TINY_JOINT_HEAD_CONFIG = {
    "hidden_size": 32,
    "width": 16,
    "routing_layers": 1,
    "layers": 1,
    "heads": 4,
    "feedforward": 32,
    "dropout": 0.1,
}


class TestClefQwen4Support(CustomTestCase):
    def setUp(self):
        self.addCleanup(restore_context, snapshot_context())
        self.addCleanup(load_joint_head_config.cache_clear)

    def _write_checkpoint(self, config, joint_head_config=None):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        root = Path(directory.name)
        (root / "config.json").write_text(json.dumps(config))
        if joint_head_config is not None:
            (root / "joint_head_config.json").write_text(json.dumps(joint_head_config))
        return directory.name

    @staticmethod
    def _tiny_qwen4_config_dict():
        tiny = json.loads(json.dumps(_QWEN4_CLEF_CONFIG))
        tiny["text_config"]["hidden_size"] = 32
        tiny["text_config"]["ple_embed_dim"] = 32
        return tiny

    @staticmethod
    def _stub_qwen4_model_and_config():
        def stub_super_init(
            self_model, config, quant_config, prefix, language_model_cls
        ):
            torch.nn.Module.__init__(self_model)
            self_model.config = config.text_config
            self_model.language_model_only = True
            self_model.visual = None
            self_model.pp_group = SimpleNamespace(is_first_rank=True, is_last_rank=True)
            self_model.lm_head = torch.nn.Linear(32, 8, bias=False)
            self_model.pooler = SimpleNamespace(kind="default")

        config = SimpleNamespace(
            architectures=["Qwen4ExpForConditionalGeneration"],
            text_config=SimpleNamespace(
                rope_parameters={},
                rope_scaling={},
                encoder_only=False,
                tie_word_embeddings=False,
            ),
        )
        return stub_super_init, config

    def test_load_joint_head_config_strips_dropout_and_keeps_unknown_keys_strict(self):
        with_dropout = self._write_checkpoint(
            _QWEN4_CLEF_CONFIG, _TINY_JOINT_HEAD_CONFIG
        )
        loaded = load_joint_head_config(with_dropout, None)
        self.assertNotIn("dropout", loaded)
        head = JointSchemaHead(**loaded)
        self.assertEqual(head.hidden_norm.normalized_shape, (32,))

        with_unknown = self._write_checkpoint(
            _QWEN4_CLEF_CONFIG, {**_TINY_JOINT_HEAD_CONFIG, "unexpected_key": 1}
        )
        with self.assertRaises(TypeError):
            JointSchemaHead(**load_joint_head_config(with_unknown, None))

        obj_uri = f"s3://bucket/{Path(with_dropout).name}"
        with mock.patch(
            "sglang.srt.configs.model_config.ObjectStorageModel.get_path",
            return_value=with_dropout,
        ) as get_path_mock:
            resolved = load_joint_head_config(obj_uri, None)
        get_path_mock.assert_called_once_with(obj_uri)
        self.assertEqual(resolved, loaded)

    def test_qwen4_model_config_and_server_args_detect_joint_head(self):
        head_cfg = {**_TINY_JOINT_HEAD_CONFIG, "hidden_size": 2048}
        clef_dir = self._write_checkpoint(_QWEN4_CLEF_CONFIG, head_cfg)
        plain_dir = self._write_checkpoint(_QWEN4_CLEF_CONFIG)
        bad_dir = self._write_checkpoint(
            _QWEN4_CLEF_CONFIG, {**head_cfg, "hidden_size": 4096}
        )

        self.assertIsNone(ModelConfig(plain_dir).joint_head_config)
        mc = ModelConfig(clef_dir)
        self.assertEqual(
            mc.hf_config.architectures, ["Qwen4ExpForConditionalGeneration"]
        )
        self.assertEqual(mc.joint_head_config["hidden_size"], 2048)
        self.assertNotIn("dropout", mc.joint_head_config)

        with override_platform(is_cuda=True):
            sa = ServerArgs(model_path=clef_dir, device="cuda")
            sa.resolve_once()
            resolved = sa.resolved_dict()
            self.assertTrue(resolved["is_embedding"])
            self.assertTrue(resolved["disable_radix_cache"])
            self.assertEqual(resolved["chunked_prefill_size"], -1)
            self.assertTrue(resolved["ple_offload_embedding"])

            for parallel_arg in ({"tp_size": 2}, {"pp_size": 2}):
                with self.assertRaises(ValueError):
                    ServerArgs(
                        model_path=clef_dir, device="cuda", **parallel_arg
                    ).resolve_once()

        with self.assertRaises(ValueError):
            ModelConfig(bad_dir)

    def test_qwen4_joint_head_attaches_and_loads_weights_strictly(self):
        tiny_qwen4 = self._tiny_qwen4_config_dict()
        clef_dir = self._write_checkpoint(tiny_qwen4, _TINY_JOINT_HEAD_CONFIG)
        plain_dir = self._write_checkpoint(tiny_qwen4)

        source_head = JointSchemaHead(
            **{k: v for k, v in _TINY_JOINT_HEAD_CONFIG.items() if k != "dropout"}
        )
        with torch.no_grad():
            source_head.prior_logit_scale.fill_(1.25)
            source_head.residual_gate.fill_(-0.75)
        save_file(
            source_head.state_dict(), str(Path(clef_dir) / "joint_head.safetensors")
        )

        stub_super_init, config = self._stub_qwen4_model_and_config()

        with (
            override_platform(is_cuda=True),
            mock.patch.object(
                Qwen3VLForConditionalGeneration, "__init__", stub_super_init
            ),
            mock.patch(
                "sglang.srt.models.qwen4_exp.get_num_fused_shared_experts",
                return_value=0,
            ),
        ):
            publish(ServerArgs(model_path=plain_dir, device="cuda"), role="test")
            plain_model = Qwen4ExpForConditionalGeneration(config)
            self.assertEqual(plain_model.pooler.kind, "default")

            publish(ServerArgs(model_path=clef_dir, device="cuda"), role="test")
            clef_model = Qwen4ExpForConditionalGeneration(config)
            self.assertIsInstance(clef_model.pooler, JointSchemaPooler)
            loaded = clef_model.load_weights([])
            expected_names = {
                f"pooler.head.{name}"
                for name, _ in clef_model.pooler.head.named_parameters()
            }
            self.assertTrue(expected_names.issubset(loaded))
            self.assertAlmostEqual(
                clef_model.pooler.head.prior_logit_scale.item(), 1.25, places=5
            )
            self.assertAlmostEqual(
                clef_model.pooler.head.residual_gate.item(), -0.75, places=5
            )
            replacement_lm = torch.nn.Parameter(torch.full((8, 32), 2.5))
            clef_model.lm_head.weight = replacement_lm
            self.assertIs(clef_model.pooler._output_embedding(), replacement_lm)

            truncated = dict(source_head.state_dict())
            truncated.pop("residual_gate")
            save_file(truncated, str(Path(clef_dir) / "joint_head.safetensors"))
            with self.assertRaises(RuntimeError):
                clef_model.load_weights([])

    def test_qwen4_joint_head_disk_weight_update_and_rejection(self):
        tiny_qwen4 = self._tiny_qwen4_config_dict()

        def write_disk_ckpt(
            lm_val: float,
            head_val=None,
            head_cfg=_TINY_JOINT_HEAD_CONFIG,
            bad_lm_shape: bool = False,
        ) -> str:
            d = self._write_checkpoint(tiny_qwen4, head_cfg)
            lm_shape = (4, 32) if bad_lm_shape else (8, 32)
            save_file(
                {"lm_head.weight": torch.full(lm_shape, lm_val, dtype=torch.float32)},
                str(Path(d) / "model.safetensors"),
            )
            (Path(d) / "model.safetensors.index.json").write_text(
                json.dumps({"weight_map": {"lm_head.weight": "model.safetensors"}})
            )
            if head_val is not None:
                h = JointSchemaHead(
                    **{k: v for k, v in head_cfg.items() if k != "dropout"}
                )
                with torch.no_grad():
                    h.prior_logit_scale.fill_(head_val)
                    h.residual_gate.fill_(head_val)
                save_file(h.state_dict(), str(Path(d) / "joint_head.safetensors"))
            return d

        dir_a = write_disk_ckpt(1.0, head_val=1.0)
        dir_b = write_disk_ckpt(2.0, head_val=2.0)
        dir_missing_head = write_disk_ckpt(3.0, head_val=None)
        dir_plain = write_disk_ckpt(4.0, head_val=None, head_cfg=None)
        alt_head_cfg = {**_TINY_JOINT_HEAD_CONFIG, "heads": 2}
        dir_bad_cfg = write_disk_ckpt(3.0, head_val=3.0, head_cfg=alt_head_cfg)
        dir_truncated_head = write_disk_ckpt(3.0, head_val=3.0)
        trunc_head = JointSchemaHead(
            **{k: v for k, v in _TINY_JOINT_HEAD_CONFIG.items() if k != "dropout"}
        ).state_dict()
        trunc_head.pop("residual_gate")
        save_file(trunc_head, str(Path(dir_truncated_head) / "joint_head.safetensors"))
        dir_bad_shape_head = write_disk_ckpt(3.0, head_val=3.0)
        bad_shape_head = JointSchemaHead(
            **{k: v for k, v in _TINY_JOINT_HEAD_CONFIG.items() if k != "dropout"}
        ).state_dict()
        bad_shape_head["residual_gate"] = torch.zeros(2)
        save_file(
            bad_shape_head, str(Path(dir_bad_shape_head) / "joint_head.safetensors")
        )
        dir_bad_backbone = write_disk_ckpt(2.0, head_val=2.0, bad_lm_shape=True)

        stub_super_init, config = self._stub_qwen4_model_and_config()

        def make_updater(model, model_path: str):
            runner = SimpleNamespace(load_config=LoadConfig(load_format="auto"))
            model_cfg = SimpleNamespace(
                model_path=model_path,
                revision=None,
                dtype=torch.float32,
                hf_config=config,
                quantization=None,
                is_lm_only=True,
            )

            def update_model_fields(new_model, *, model_path, load_format, load_config):
                runner.load_config = load_config
                get_context().override(
                    "model_runner.update_model_fields",
                    model_path=model_path,
                    load_format=load_format,
                )

            return WeightUpdater(
                tp_rank=0,
                device="cpu",
                gpu_id=0,
                model_config=model_cfg,
                custom_weight_loaders={},
                get_model=lambda: model,
                update_model_fields=update_model_fields,
                recapture_cuda_graph=lambda: None,
                get_model_runner=lambda: runner,
            )

        with (
            override_platform(is_cuda=True),
            mock.patch.object(
                Qwen3VLForConditionalGeneration, "__init__", stub_super_init
            ),
            mock.patch(
                "sglang.srt.models.qwen4_exp.get_num_fused_shared_experts",
                return_value=0,
            ),
            mock.patch.object(
                weight_updater, "get_available_gpu_memory", return_value=0
            ),
            mock.patch.object(
                weight_updater, "get_pp_stage_load_group", return_value=None
            ),
            mock.patch.object(weight_updater, "monkey_patch_torch_reductions"),
            mock.patch(
                "sglang.srt.model_loader.loader.is_cuda_alike", return_value=False
            ),
        ):
            publish(
                ServerArgs(model_path=dir_a, device="cuda"),
                role="test",
                ranks=SpawnRanks(world_rank=0),
            )
            clef_model = Qwen4ExpForConditionalGeneration(config)
            updater = make_updater(clef_model, dir_a)
            ok, msg = updater.update_weights_from_disk(dir_a, "auto")
            self.assertTrue(ok, msg)
            self.assertAlmostEqual(clef_model.lm_head.weight[0, 0].item(), 1.0)
            self.assertAlmostEqual(clef_model.pooler.head.prior_logit_scale.item(), 1.0)

            ok, msg = updater.update_weights_from_disk(dir_b, "auto")
            self.assertTrue(ok, msg)
            self.assertEqual(get_model().model_path, dir_b)
            self.assertAlmostEqual(clef_model.lm_head.weight[0, 0].item(), 2.0)
            self.assertAlmostEqual(clef_model.pooler.head.prior_logit_scale.item(), 2.0)

            ok, msg = updater.update_weights_from_disk(dir_a, "auto")
            self.assertTrue(ok, msg)
            self.assertEqual(get_model().model_path, dir_a)
            self.assertAlmostEqual(clef_model.lm_head.weight[0, 0].item(), 1.0)
            self.assertAlmostEqual(clef_model.pooler.head.prior_logit_scale.item(), 1.0)

            for bad_dir, expected_err in (
                (dir_missing_head, "joint_head.safetensors is invalid"),
                (dir_plain, "missing joint_head_config.json"),
                (
                    dir_bad_cfg,
                    "does not match the loaded joint-schema head configuration",
                ),
                (dir_truncated_head, "keys or shapes do not match"),
                (dir_bad_shape_head, "keys or shapes do not match"),
            ):
                with (
                    self.subTest(bad_dir=bad_dir),
                    mock.patch.object(
                        clef_model, "load_weights", wraps=clef_model.load_weights
                    ) as load_spy,
                ):
                    ok, msg = updater.update_weights_from_disk(bad_dir, "auto")
                    self.assertFalse(ok)
                    self.assertIn(expected_err, msg)
                    load_spy.assert_not_called()
                    self.assertEqual(get_model().model_path, dir_a)
                    self.assertIsNone(clef_model._weights_invalid_error)
                    self.assertAlmostEqual(clef_model.lm_head.weight[0, 0].item(), 1.0)
                    self.assertAlmostEqual(
                        clef_model.pooler.head.prior_logit_scale.item(), 1.0
                    )

            ok, msg = updater.update_weights_from_disk(dir_bad_backbone, "auto")
            self.assertFalse(ok)
            self.assertIn("Rolled back", msg)
            self.assertEqual(get_model().model_path, dir_a)
            self.assertAlmostEqual(clef_model.lm_head.weight[0, 0].item(), 1.0)
            self.assertAlmostEqual(clef_model.pooler.head.prior_logit_scale.item(), 1.0)

            attn_weight = clef_model.pooler.head.layers[0].self_attn.in_proj_weight
            updater.begin_weight_update()
            ok, msg = updater.update_weights_from_tensor(
                [
                    ("pooler.head.residual_gate", torch.tensor(7.0)),
                    (
                        "pooler.head.layers.0.self_attn.in_proj_weight",
                        torch.full_like(attn_weight, 0.25),
                    ),
                    ("lm_head.weight", torch.full((8, 32), 7.0)),
                ]
            )
            self.assertTrue(ok, msg)
            self.assertAlmostEqual(clef_model.pooler.head.residual_gate.item(), 7.0)
            self.assertAlmostEqual(attn_weight[0, 0].item(), 0.25)
            self.assertAlmostEqual(clef_model.lm_head.weight[0, 0].item(), 7.0)

            ok, msg = updater.update_weights_from_tensor(
                [("lm_head.weight", torch.full((8, 32), 8.0))]
            )
            self.assertTrue(ok, msg)
            self.assertAlmostEqual(clef_model.lm_head.weight[0, 0].item(), 8.0)
            self.assertAlmostEqual(clef_model.pooler.head.residual_gate.item(), 7.0)
            self.assertAlmostEqual(attn_weight[0, 0].item(), 0.25)

            stored_head = load_file(str(Path(dir_b) / "joint_head.safetensors"))
            stored_head["residual_gate"] = torch.tensor(5.5)
            stored_head["joint_logit_scale"] = torch.tensor(2.25)
            ok, msg = updater.update_weights_from_tensor(list(stored_head.items()))
            self.assertTrue(ok, msg)
            self.assertAlmostEqual(clef_model.pooler.head.residual_gate.item(), 5.5)
            self.assertAlmostEqual(
                clef_model.pooler.head.joint_logit_scale.item(), 2.25
            )
            self.assertIsNone(updater.end_weight_update(run_post_load=False))

            bucket = FlattenedTensorBucket(
                named_tensors=[("pooler.head.residual_gate", torch.tensor(6.0))]
            )
            ok, msg = updater.update_weights_from_tensor(
                {
                    "flattened_tensor": bucket.flattened_tensor,
                    "metadata": bucket.metadata,
                },
                load_format="flattened_bucket",
            )
            self.assertTrue(ok, msg)
            self.assertAlmostEqual(clef_model.pooler.head.residual_gate.item(), 6.0)

            updater.begin_weight_update()
            ok, msg = updater.update_weights_from_tensor(
                [("pooler.head.residual_gate", torch.tensor(9.0))],
                load_format="direct",
            )
            self.assertTrue(ok, msg)
            ok, msg = updater.load_weights_from_distributed(
                [("lm_head.weight", torch.full((8, 32), 10.0))]
            )
            self.assertTrue(ok, msg)
            self.assertAlmostEqual(clef_model.lm_head.weight[0, 0].item(), 10.0)
            self.assertAlmostEqual(clef_model.pooler.head.residual_gate.item(), 9.0)
            self.assertIsNone(updater.end_weight_update(run_post_load=False))

            ok, msg = updater.update_weights_from_disk(
                dir_a, "auto", weight_name_filter=lambda name: name == "lm_head.weight"
            )
            self.assertTrue(ok, msg)
            self.assertAlmostEqual(clef_model.lm_head.weight[0, 0].item(), 1.0)
            self.assertAlmostEqual(clef_model.pooler.head.residual_gate.item(), 9.0)

            ok, msg = updater.update_weights_from_disk(dir_b, "auto")
            self.assertTrue(ok, msg)
            self.assertAlmostEqual(clef_model.lm_head.weight[0, 0].item(), 2.0)
            self.assertAlmostEqual(clef_model.pooler.head.residual_gate.item(), 2.0)

            class _FakeIPCWorker:
                def __init__(self, runner):
                    pass

                def update_weights_from_ipc(self, handles):
                    clef_model.load_weights(
                        [("pooler.head.residual_gate", torch.tensor(11.0))]
                    )
                    clef_model.load_weights(
                        [("lm_head.weight", torch.full((8, 32), 11.0))]
                    )

            with mock.patch.dict(
                sys.modules,
                {
                    "sglang.srt.checkpoint_engine.checkpoint_engine_worker": SimpleNamespace(
                        SGLangCheckpointEngineWorkerExtensionImpl=_FakeIPCWorker
                    )
                },
            ):
                ok, msg = updater.update_weights_from_ipc(
                    SimpleNamespace(zmq_handles=[])
                )
            self.assertTrue(ok, msg)
            self.assertAlmostEqual(clef_model.lm_head.weight[0, 0].item(), 11.0)
            self.assertAlmostEqual(clef_model.pooler.head.residual_gate.item(), 11.0)

            publish(ServerArgs(model_path=dir_plain, device="cuda"), role="test")
            plain_model = Qwen4ExpForConditionalGeneration(config)
            with torch.no_grad():
                plain_model.lm_head.weight.fill_(4.0)
            plain_updater = make_updater(plain_model, dir_plain)
            ok, msg = plain_updater.update_weights_from_disk(dir_a, "auto")
            self.assertFalse(ok)
            self.assertAlmostEqual(plain_model.lm_head.weight[0, 0].item(), 4.0)

            publish(
                ServerArgs(
                    model_path=dir_plain, device="cuda", load_format="presharded"
                ),
                role="test",
            )
            adapter_cfg = SimpleNamespace(model_path="base/qwen")
            with weight_updater._model_source_scope(adapter_cfg, "base/qwen"):
                self.assertEqual(get_model().model_path, dir_plain)
                self.assertEqual(get_model().load_format, "presharded")
            same_cfg = SimpleNamespace(model_path=dir_b, revision="rev-b")
            with weight_updater._model_source_scope(same_cfg, dir_plain):
                self.assertEqual(get_model().model_path, dir_b)
                self.assertEqual(get_model().revision, "rev-b")
                self.assertEqual(get_model().load_format, "presharded")
            self.assertEqual(get_model().model_path, dir_plain)
            self.assertIsNone(get_model().revision)

    def test_warmup_routes_qwen4_joint_head_to_systemone(self):
        head_cfg = {**_TINY_JOINT_HEAD_CONFIG, "hidden_size": 2048}
        clef_dir = self._write_checkpoint(_QWEN4_CLEF_CONFIG, head_cfg)
        plain_dir = self._write_checkpoint(_QWEN4_CLEF_CONFIG)
        model_info = {
            "is_generation": False,
            "architectures": ["Qwen4ExpForConditionalGeneration"],
            "is_multimodal": True,
        }

        for model_path, expected_route in (
            (clef_dir, "/v1/systemone"),
            (plain_dir, "/encode"),
        ):
            with self.subTest(expected_route=expected_route):
                with override_platform(is_cuda=True):
                    sa = ServerArgs(model_path=model_path, device="cuda")
                    publish(sa, role="test")
                    fake_state = SimpleNamespace(
                        tokenizer_manager=SimpleNamespace(
                            model_config=SimpleNamespace(
                                hf_config=SimpleNamespace(
                                    model_type="qwen4_exp",
                                    architectures=["Qwen4ExpForConditionalGeneration"],
                                )
                            )
                        )
                    )
                    get_resp = SimpleNamespace(
                        status_code=200, text="ok", json=lambda: model_info
                    )
                    post_resp = SimpleNamespace(status_code=200, text="ok")
                    with (
                        mock.patch.object(http_server, "_global_state", fake_state),
                        mock.patch.object(http_server.time, "sleep"),
                        mock.patch.object(http_server, "_mark_server_up"),
                        mock.patch.object(
                            http_server.requests, "get", return_value=get_resp
                        ),
                        mock.patch.object(
                            http_server.requests, "post", return_value=post_resp
                        ) as post,
                    ):
                        self.assertTrue(http_server._execute_server_warmup(sa))
                    post.assert_called_once()
                    self.assertTrue(post.call_args.args[0].endswith(expected_route))

    def test_resolve_hf_image_token_counts_supports_qwen4_vl_processor(self):
        image_processor = Qwen2VLImageProcessor(
            size={"shortest_edge": 65536, "longest_edge": 16777216},
            patch_size=16,
            temporal_patch_size=2,
            merge_size=2,
        )

        class Qwen4VLProcessor:
            def __init__(self, ip):
                self.image_processor = ip

        qwen4_proc = Qwen4VLProcessor(image_processor)
        pil_images = [
            Image.new("RGB", (32, 32)),
            Image.new("RGB", (1024, 768)),
            Image.new("RGB", (1920, 1080)),
        ]
        expected = [
            int(
                image_processor(images=[img], return_tensors="pt")["image_grid_thw"][0]
                .prod()
                .item()
                // (image_processor.merge_size**2)
            )
            for img in pil_images
        ]
        self.assertEqual(
            resolve_hf_image_token_counts(qwen4_proc, pil_images), expected
        )

        tensor_images = [torch.zeros(3, img.height, img.width) for img in pil_images]
        self.assertEqual(
            resolve_hf_image_token_counts(qwen4_proc, tensor_images), expected
        )

        cap_config = {"size": {"shortest_edge": 65536, "longest_edge": 262144}}
        expected_cap = [
            int(
                image_processor(
                    images=[img], size=cap_config["size"], return_tensors="pt"
                )["image_grid_thw"][0]
                .prod()
                .item()
                // (image_processor.merge_size**2)
            )
            for img in pil_images
        ]
        self.assertEqual(
            resolve_hf_image_token_counts(qwen4_proc, pil_images, cap_config),
            expected_cap,
        )
        self.assertLess(expected_cap[1], expected[1])

        floor_config = {"min_pixels": 1048576}
        expected_floor = [
            int(
                image_processor(
                    images=[img],
                    size={"shortest_edge": 1048576, "longest_edge": 16777216},
                    return_tensors="pt",
                )["image_grid_thw"][0]
                .prod()
                .item()
                // (image_processor.merge_size**2)
            )
            for img in pil_images
        ]
        self.assertEqual(
            resolve_hf_image_token_counts(qwen4_proc, pil_images, floor_config),
            expected_floor,
        )
        self.assertGreater(expected_floor[1], expected[1])

        seen_kwargs = {}

        def fake_count(image_sizes, **kwargs):
            seen_kwargs.clear()
            seen_kwargs.update(kwargs)
            return SimpleNamespace(
                num_image_tokens=[len(image_sizes) * 10 for _ in image_sizes]
            )

        standard_proc = SimpleNamespace(_get_num_multimodal_tokens=fake_count)
        self.assertEqual(
            resolve_hf_image_token_counts(standard_proc, pil_images), [30, 30, 30]
        )
        self.assertEqual(seen_kwargs, {})
        self.assertEqual(
            resolve_hf_image_token_counts(standard_proc, pil_images, cap_config),
            [30, 30, 30],
        )
        self.assertEqual(seen_kwargs["size"], cap_config["size"])
        self.assertEqual(seen_kwargs["min_pixels"], 65536)
        self.assertEqual(seen_kwargs["max_pixels"], 262144)

        base_stub = SimpleNamespace(_processor=qwen4_proc, image_config=cap_config)
        self.assertEqual(
            BaseMultimodalProcessor.resolve_image_token_counts(base_stub, pil_images),
            expected_cap,
        )
        token_space_stub = SimpleNamespace(
            _core=SimpleNamespace(
                _processor=qwen4_proc, mm_process_config={"image": cap_config}
            )
        )
        self.assertEqual(
            TokenSpaceSGLangProcessor.resolve_image_token_counts(
                token_space_stub, pil_images
            ),
            expected_cap,
        )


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
