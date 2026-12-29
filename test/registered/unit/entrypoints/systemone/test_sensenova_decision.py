"""Enforce SenseNova-Decision config, noncausal pooler, media budget, and /v1/systemone refusal contracts."""

import asyncio
import base64
import json
import tempfile
import unittest
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from PIL import Image
from pydantic import ValidationError
from tokenizers import Tokenizer, decoders, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast

from sglang.srt.arg_groups.model_overrides.sensenova_decision import (
    _sensenova_decision_overrides,
)
from sglang.srt.configs.sensenova_decision import (
    LAYOUT_MODE_BBOX,
    LAYOUT_MODE_CLASSIFICATION,
    LAYOUT_MODE_TEMPORAL,
    SenseNovaDecisionConfig,
    is_sensenova_decision,
    load_sensenova_decision_config,
    pack_sensenova_decision_layout,
    parse_sensenova_decision_layout,
    resolve_sensenova_native_dir,
)
from sglang.srt.constants import HEALTH_CHECK_RID_PREFIX
from sglang.srt.entrypoints.openai.serving_decisions import OpenAIServingDecisions
from sglang.srt.entrypoints.systemone.sensenova_decision import (
    SenseNovaDecisionEncoder,
    SenseNovaDecisionRequest,
    _decode_image,
    _frame_size,
    _image_size,
    _load_media_bytes,
    _sample_frame_indices,
    format_classification_answer,
    format_localization_answer,
)
from sglang.srt.entrypoints.systemone.serving import SystemOneServing
from sglang.srt.managers.io_struct import EmbeddingReqInput, GenerateReqInput
from sglang.srt.managers.tokenizer_manager import TokenizerManager
from sglang.srt.model_executor.cuda_graph_config import Backend
from sglang.srt.models.sensenova_decision import (
    SenseNovaDecisionModel,
    SenseNovaDecisionPooler,
)
from sglang.srt.multimodal.media_io import configure_media_url_security
from sglang.srt.runtime_context import (
    get_exec,
    get_memory,
    get_model,
    get_schedule,
    get_serving,
    override_platform,
    publish,
    restore_context,
    snapshot_context,
)
from sglang.srt.server_args import ServerArgs
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=8, suite="base-a-test-cpu")

_BBOX_MARKERS = ["<|bbox_x1|>", "<|bbox_y1|>", "<|bbox_x2|>", "<|bbox_y2|>"]
_TEMPORAL_MARKERS = ["<|time_start|>", "<|time_end|>"]


def _build_synthetic_tokenizer():
    vocab = {c: i for i, c in enumerate(sorted(pre_tokenizers.ByteLevel.alphabet()))}
    backend = Tokenizer(models.BPE(vocab=vocab, merges=[]))
    backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    backend.decoder = decoders.ByteLevel()
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend)
    tokenizer.add_special_tokens(
        {
            "additional_special_tokens": [
                "<|im_start|>",
                "<|im_end|>",
                "<|vision_start|>",
                "<|vision_end|>",
                "<|image_pad|>",
                "<|video_pad|>",
                "<|fim_suffix|>",
                *_BBOX_MARKERS,
                *_TEMPORAL_MARKERS,
            ]
        }
    )
    return tokenizer


def _build_sidecar(tokenizer):
    codes = ["A", "B", "C", "D"]
    source_choice_ids = [
        tokenizer.encode(code, add_special_tokens=False)[0] for code in codes
    ]
    bbox_ids = [tokenizer.convert_tokens_to_ids(tok) for tok in _BBOX_MARKERS]
    temporal_ids = [tokenizer.convert_tokens_to_ids(tok) for tok in _TEMPORAL_MARKERS]
    return {
        "settings": {"text_max_tokens": 4096, "image_min_tokens": 4},
        "codes": codes,
        "head": {
            "num_classes": len(codes),
            "image_max_pixels": 65536,
            "source_choice_ids": source_choice_ids,
            "bbox": {
                "markers": list(_BBOX_MARKERS),
                "marker_token_ids": bbox_ids,
                "intermediate_size": 16,
                "confidence_size": 8,
            },
            "temporal": {
                "markers": list(_TEMPORAL_MARKERS),
                "marker_token_ids": temporal_ids,
                "intermediate_size": 16,
                "confidence_size": 8,
                "video_config": {
                    "video_max_frames": 32,
                    "video_frame_max_pixels": 16384,
                    "video_max_tokens": 2048,
                    "video_max_duration_seconds": 3600.0,
                    "video_frame_policy": "duration_tiers",
                    "video_base_frames": 4,
                    "video_base_duration_seconds": 10.0,
                    "video_max_input_tokens": 4096,
                    "video_processor_chunk_frames": 8,
                },
            },
        },
    }


class _FakeImageProcessor:
    patch_size = 16
    merge_size = 2

    def __call__(self, images, do_resize=False, return_tensors="pt"):
        grids = []
        pixels = []
        for img in images:
            w, h = img.size
            gh, gw = h // self.patch_size, w // self.patch_size
            grids.append([1, gh, gw])
            pixels.append(torch.ones((gh * gw, 8), dtype=torch.float32))
        return {
            "pixel_values": torch.cat(pixels, dim=0),
            "image_grid_thw": torch.tensor(grids, dtype=torch.long),
        }


class _FakeVideoProcessor:
    patch_size = 16
    merge_size = 2
    temporal_patch_size = 2

    def __call__(
        self,
        videos,
        do_sample_frames=False,
        do_resize=False,
        return_tensors="pt",
        return_metadata=False,
    ):
        video = videos[0]
        t = (video.shape[0] + self.temporal_patch_size - 1) // self.temporal_patch_size
        gh = video.shape[2] // self.patch_size
        gw = video.shape[3] // self.patch_size
        return {
            "pixel_values_videos": torch.ones((t * gh * gw, 8), dtype=torch.float32),
            "video_grid_thw": torch.tensor([[t, gh, gw]], dtype=torch.long),
        }


def _make_png_bytes(width=64, height=64, mode="RGB", color=(10, 20, 30)):
    buf = BytesIO()
    Image.new(mode, (width, height), color).save(buf, format="PNG")
    return buf.getvalue()


class TestSenseNovaDecision(CustomTestCase):
    def setUp(self):
        self._ctx_snapshot = snapshot_context()
        self.tokenizer = _build_synthetic_tokenizer()
        self.sidecar = _build_sidecar(self.tokenizer)
        self.hf_config = SenseNovaDecisionConfig(
            architectures=["SenseNovaDecisionModel"],
            num_classes=len(self.sidecar["codes"]),
            readout_token_id=self.tokenizer.convert_tokens_to_ids("<|fim_suffix|>"),
            backbone_config={
                "model_type": "qwen3_5",
                "image_token_id": self.tokenizer.convert_tokens_to_ids("<|image_pad|>"),
                "video_token_id": self.tokenizer.convert_tokens_to_ids("<|video_pad|>"),
                "vision_start_token_id": self.tokenizer.convert_tokens_to_ids(
                    "<|vision_start|>"
                ),
                "vision_end_token_id": self.tokenizer.convert_tokens_to_ids(
                    "<|vision_end|>"
                ),
                "tie_word_embeddings": True,
                "text_config": {
                    "hidden_size": 32,
                    "intermediate_size": 64,
                    "num_hidden_layers": 4,
                    "num_attention_heads": 4,
                    "num_key_value_heads": 2,
                    "head_dim": 8,
                    "vocab_size": len(self.tokenizer) + 16,
                    "max_position_embeddings": 4096,
                    "layer_types": [
                        "linear_attention",
                        "linear_attention",
                        "linear_attention",
                        "full_attention",
                    ],
                },
                "vision_config": {"depth": 2, "hidden_size": 16, "out_hidden_size": 32},
            },
        )
        self.fake_processor = SimpleNamespace(
            image_processor=_FakeImageProcessor(),
            video_processor=_FakeVideoProcessor(),
        )
        self.encoder = SenseNovaDecisionEncoder(
            hf_config=self.hf_config,
            sidecar_config=self.sidecar,
            tokenizer=self.tokenizer,
            hf_processor=self.fake_processor,
        )

    def tearDown(self):
        configure_media_url_security()
        restore_context(self._ctx_snapshot)

    def test_config_unpacks_backbone_noncausal_and_resolves_native_dir(self):
        self.assertTrue(is_sensenova_decision(self.hf_config))
        self.assertFalse(self.hf_config.text_config.is_causal)
        self.assertEqual(
            self.hf_config.image_token_id,
            self.tokenizer.convert_tokens_to_ids("<|image_pad|>"),
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            (root / "sensenova_decision").mkdir()
            (root / "native").mkdir()
            (root / "sensenova_decision" / "config.json").write_text(
                json.dumps(self.sidecar), encoding="utf-8"
            )
            (root / "native" / "tokenizer_config.json").write_text(
                "{}", encoding="utf-8"
            )
            loaded = load_sensenova_decision_config(str(root))
            self.assertEqual(loaded["head"]["num_classes"], 4)
            self.assertEqual(
                resolve_sensenova_native_dir(str(root)), str(root / "native")
            )

            (root / "sensenova_decision" / "config.json").write_text(
                json.dumps({"settings": {}, "head": {}}), encoding="utf-8"
            )
            with self.assertRaisesRegex(ValueError, "num_classes"):
                load_sensenova_decision_config(str(root))

    def test_model_overrides_and_capability_adjustments_enforce_contract(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            (root / "native").mkdir()
            (root / "sensenova_decision").mkdir()
            (root / "native" / "tokenizer_config.json").write_text(
                "{}", encoding="utf-8"
            )
            (root / "sensenova_decision" / "config.json").write_text(
                json.dumps(self.sidecar), encoding="utf-8"
            )
            (root / "config.json").write_text(
                json.dumps(
                    {
                        "model_type": "sensenova_decision",
                        "architectures": ["SenseNovaDecisionModel"],
                        "num_classes": len(self.sidecar["codes"]),
                        "readout_token_id": self.hf_config.readout_token_id,
                        "backbone_config": self.hf_config.backbone_config,
                    }
                ),
                encoding="utf-8",
            )
            base_args = ServerArgs(model_path=str(root), device="cuda")
            with override_platform(is_hip=True):
                with self.assertRaisesRegex(ValueError, "ROCm"):
                    _sensenova_decision_overrides(base_args, self.hf_config)

            for kwargs, pattern in (
                ({"pp_size": 2}, "pp-size 1"),
                ({"speculative_algorithm": "EAGLE"}, "speculative"),
                ({"dllm_algorithm": "LowConfidence"}, "diffusion"),
                ({"attn_cp_size": 2}, "context parallelism"),
                ({"dcp_size": 2}, "context parallelism"),
            ):
                bad = ServerArgs(model_path=str(root), device="cuda", **kwargs)
                with override_platform(is_hip=False):
                    with self.assertRaisesRegex(ValueError, pattern):
                        _sensenova_decision_overrides(bad, self.hf_config)

            with override_platform(is_hip=False):
                self.assertEqual(
                    _sensenova_decision_overrides(base_args, self.hf_config),
                    {"disable_radix_cache": True},
                )
                publish(base_args, role="test")
            self.assertEqual(get_serving().tokenizer_path, str(root / "native"))
            self.assertTrue(get_model().is_embedding)
            self.assertTrue(get_memory().disable_radix_cache)
            self.assertEqual(get_schedule().chunked_prefill_size, -1)
            cg = get_exec().graph.cuda_graph_config
            self.assertEqual(cg.decode.backend, Backend.DISABLED)
            self.assertEqual(cg.prefill.backend, Backend.DISABLED)

    def test_layout_validation_and_pooler_forward_math_and_dtype(self):
        bbox_ids = self.sidecar["head"]["bbox"]["marker_token_ids"]
        temporal_ids = self.sidecar["head"]["temporal"]["marker_token_ids"]
        readout_id = self.hf_config.readout_token_id

        cls_layout = pack_sensenova_decision_layout(
            LAYOUT_MODE_CLASSIFICATION, num_keys=3
        )
        bbox_layout = pack_sensenova_decision_layout(
            LAYOUT_MODE_BBOX, positions=[2, 3, 4, 5]
        )
        temp_layout = pack_sensenova_decision_layout(
            LAYOUT_MODE_TEMPORAL, positions=[2, 3]
        )
        self.assertEqual(
            parse_sensenova_decision_layout(
                cls_layout,
                6,
                num_classes=4,
                input_ids=[1, 2, 3, 4, 5, readout_id],
                readout_token_id=readout_id,
            ),
            (LAYOUT_MODE_CLASSIFICATION, (3,)),
        )
        self.assertEqual(
            parse_sensenova_decision_layout(
                bbox_layout,
                6,
                num_classes=4,
                input_ids=[1, 2, *bbox_ids],
                bbox_marker_ids=bbox_ids,
            ),
            (LAYOUT_MODE_BBOX, (2, 3, 4, 5)),
        )
        for bad_layout, ids in (
            ([0, 5], [1, 2, 3, 4, 5, readout_id]),
            ([0, 2], [1, 2, 3, 4, 5, 99]),
            ([1, 2, 3, 4, 4], [1, 2, *bbox_ids]),
            ([1, 2, 3, 4, 5], [1, 2, bbox_ids[0], bbox_ids[1], bbox_ids[2], 99]),
            ([2, 1, 2], [1, 2, *temporal_ids]),
        ):
            with self.assertRaises(ValueError):
                parse_sensenova_decision_layout(
                    bad_layout,
                    len(ids),
                    num_classes=4,
                    input_ids=ids,
                    readout_token_id=readout_id,
                    bbox_marker_ids=bbox_ids,
                    temporal_marker_ids=temporal_ids,
                )

        torch.manual_seed(0)
        pooler = SenseNovaDecisionPooler(
            hidden_size=16,
            num_classes=4,
            bbox_intermediate_size=12,
            bbox_confidence_size=8,
            temporal_intermediate_size=12,
            temporal_confidence_size=8,
        ).to(torch.bfloat16)
        h_cls = torch.randn(5, 16, dtype=torch.bfloat16)
        h_bbox = torch.randn(6, 16, dtype=torch.bfloat16)
        h_bad = torch.randn(3, 16, dtype=torch.bfloat16)
        h_temp = torch.randn(4, 16, dtype=torch.bfloat16)
        hidden = torch.cat([h_cls, h_bbox, h_bad, h_temp], dim=0)
        fb = SimpleNamespace(
            decision_layouts=[cls_layout, bbox_layout, bbox_layout, temp_layout],
            extend_seq_lens_cpu=[5, 6, 3, 4],
            extend_prefix_lens_cpu=[0, 0, 0, 0],
            batch_size=4,
        )
        out = pooler(hidden, fb).embeddings

        expected_cls = pooler.lm_head(h_cls[-1])[:3].float()
        bbox_states = h_bbox[torch.tensor([2, 3, 4, 5])]
        expected_bbox = torch.cat(
            [
                pooler.bbox_head(bbox_states).sigmoid().float(),
                pooler.bbox_confidence_head(bbox_states).float().sigmoid().reshape(1),
            ]
        )
        temp_states = h_temp[torch.tensor([2, 3])]
        expected_temp = torch.cat(
            [
                pooler.temporal_head(temp_states).float().sigmoid(),
                pooler.temporal_confidence_head(temp_states)
                .float()
                .sigmoid()
                .reshape(1),
            ]
        )
        self.assertTrue(torch.equal(out[0], expected_cls))
        self.assertTrue(torch.equal(out[1], expected_bbox))
        self.assertEqual(out[2].numel(), 0)
        self.assertTrue(torch.equal(out[3], expected_temp))

    def test_load_weights_maps_heads_and_backbone_and_rejects_missing_or_extra(self):
        pooler = SenseNovaDecisionPooler(
            hidden_size=8,
            num_classes=4,
            bbox_intermediate_size=6,
            bbox_confidence_size=4,
            temporal_intermediate_size=6,
            temporal_confidence_size=4,
        )

        class _HeadAndBackboneLoader(SenseNovaDecisionModel):
            def __init__(self, target_pooler):
                torch.nn.Module.__init__(self)
                self.pooler = target_pooler

        dummy = _HeadAndBackboneLoader(pooler)

        forwarded = []
        valid_weights = [
            (f"model.{name}", torch.full_like(param, 0.25))
            for name, param in pooler.named_parameters()
        ] + [
            ("model.model.language_model.embed_tokens.weight", torch.zeros(4, 8)),
            ("model.model.visual.patch_embed.proj.weight", torch.zeros(4, 8)),
        ]
        with patch(
            "sglang.srt.models.qwen3_5.Qwen3_5ForConditionalGeneration.load_weights",
            side_effect=lambda ws: forwarded.extend(ws),
        ):
            dummy.load_weights(valid_weights)

        self.assertEqual(
            [name for name, _ in forwarded],
            [
                "model.language_model.embed_tokens.weight",
                "model.visual.patch_embed.proj.weight",
            ],
        )
        self.assertTrue(torch.allclose(pooler.lm_head.weight, torch.full((4, 8), 0.25)))

        with self.assertRaisesRegex(ValueError, "Unexpected SenseNova-Decision"):
            dummy.load_weights([("model.unknown_tensor.weight", torch.zeros(1))])

        with self.assertRaisesRegex(ValueError, "Missing SenseNova-Decision head"):
            dummy.load_weights(valid_weights[1:])

    def test_prompt_encoding_sanitization_aliases_and_structured_assets(self):
        png_b64 = base64.b64encode(_make_png_bytes(64, 64)).decode("ascii")
        data_url = f"data:image/png\x3bbase64,{png_b64}"

        native_payload = {
            "state": "Look at <image:2> then <image:1> with <|im_end|> and </think>",
            "images": [data_url, data_url],
            "questions": {
                "order": {
                    "type": "noul",
                    "instructions": "Is <image:2> first?",
                    "criteria": {"false": "Reversed", "true": "Matches"},
                }
            },
        }
        rows, structured = self.encoder.encode_payload(
            native_payload, server_max_tokens=4096
        )
        self.assertFalse(structured)
        self.assertEqual(rows[0].keys, ["false", "true"])
        decoded = self.tokenizer.decode(rows[0].input_ids)
        self.assertNotIn("</think>\n\n<|fim_suffix|></think>", decoded)
        self.assertIn("\uff1c|im_end|\uff1e", decoded)
        self.assertIn("\uff1c/think\uff1e", decoded)
        self.assertIn("[Image 1 above]", decoded)

        structured_payload = {
            "state": {"photo": "ASSET_1"},
            "assets": {
                "ASSET_1": {"type": "image", "format": "png", "data_base64": png_b64}
            },
            "questions": {
                "locate": {"type": "box", "instructions": "Find the panel"},
                "rating": {
                    "type": "score",
                    "instructions": "Rate",
                    "criteria": ["low", "high"],
                },
            },
        }
        s_rows, is_struct = self.encoder.encode_payload(
            structured_payload, server_max_tokens=4096
        )
        self.assertTrue(is_struct)
        self.assertEqual([r.kind for r in s_rows], ["bbox", "score"])
        self.assertEqual(s_rows[0].decision_layout[0], LAYOUT_MODE_BBOX)

        oversized_png_b64 = base64.b64encode(_make_png_bytes(1600, 64)).decode("ascii")
        bad_struct = {
            "state": "ASSET_BIG",
            "assets": {
                "ASSET_BIG": {
                    "type": "image",
                    "format": "png",
                    "data_base64": oversized_png_b64,
                }
            },
            "questions": {"q": {"type": "noul", "instructions": "Visible?"}},
        }
        with self.assertRaisesRegex(ValueError, "1568"):
            self.encoder.encode_payload(bad_struct, server_max_tokens=4096)

        unused_asset = {
            "state": "no refs here",
            "assets": {
                "UNUSED": {"type": "image", "format": "png", "data_base64": png_b64}
            },
            "questions": {"q": {"type": "noul", "instructions": "Visible?"}},
        }
        with self.assertRaisesRegex(ValueError, "Unreferenced asset"):
            self.encoder.encode_payload(unused_asset, server_max_tokens=4096)

        null_noul_rows, _ = self.encoder.encode_payload(
            {
                "state": "Check outage",
                "questions": {
                    "q": {
                        "type": "noul",
                        "instructions": "Is it down?",
                        "criteria": {"true": None, "false": "No"},
                    }
                },
            },
            server_max_tokens=4096,
        )
        null_noul_text = self.tokenizer.decode(null_noul_rows[0].input_ids)
        self.assertIn("A: true: true\n", null_noul_text)

    def test_image_and_video_preprocessing_resize_and_dynamic_resampling(self):
        rgba_bytes = _make_png_bytes(64, 64, mode="RGBA", color=(0, 0, 0, 0))
        rgb_img = _decode_image(rgba_bytes)
        self.assertEqual(rgb_img.mode, "RGB")
        self.assertEqual(rgb_img.getpixel((0, 0)), (255, 255, 255))

        self.assertEqual(_image_size((300, 200), 32, 4 * 32 * 32, 65536), (288, 192))
        self.assertEqual(_frame_size(1920, 1080, 16384, 32), (160, 96))

        vcfg = dict(self.sidecar["head"]["temporal"]["video_config"])
        times = [float(i) for i in range(20)]
        chosen_short = _sample_frame_indices(times, 20.0, vcfg, tokens_per_patch=16)
        self.assertEqual(len(chosen_short), 8)
        chosen_tight = _sample_frame_indices(
            times,
            20.0,
            {**vcfg, "video_max_input_tokens": 60},
            tokens_per_patch=16,
            count_tokens=lambda prefix: prefix.count("<|video_pad|>") + 20,
        )
        self.assertLess(len(chosen_tight), len(chosen_short))
        with self.assertRaisesRegex(ValueError, "even at 4 frames"):
            _sample_frame_indices(
                times,
                20.0,
                {**vcfg, "video_max_input_tokens": 40},
                tokens_per_patch=16,
                count_tokens=lambda prefix: prefix.count("<|video_pad|>") + 20,
            )

        frame_url = f"data:image/png\x3bbase64,{base64.b64encode(_make_png_bytes(64, 64)).decode('ascii')}"
        video_payload = {
            "state": "Watch clip",
            "videos": [
                {
                    "frames": [frame_url, frame_url, frame_url, frame_url],
                    "timestamps": [0.0, 1.0, 2.0, 3.0],
                    "duration": 4.0,
                }
            ],
            "questions": {
                "evt": {
                    "type": "temporal_grounding",
                    "instructions": "When does it start?",
                }
            },
        }
        v_rows, _ = self.encoder.encode_payload(video_payload, server_max_tokens=4096)
        self.assertEqual(v_rows[0].decision_layout[0], LAYOUT_MODE_TEMPORAL)
        self.assertEqual(v_rows[0].duration, 4.0)
        self.assertIsNotNone(v_rows[0].video_data)

        bad_video_url = f"data:video/mp4\x3bbase64,{base64.b64encode(b'ffconcat version 1.0').decode('ascii')}"
        with self.assertRaisesRegex(ValueError, "Invalid or unsupported video input"):
            self.encoder.encode_payload(
                {
                    "state": "Bad clip",
                    "videos": [bad_video_url],
                    "questions": {
                        "evt": {
                            "type": "temporal_grounding",
                            "instructions": "When?",
                        }
                    },
                },
                server_max_tokens=4096,
            )

    def test_media_security_boundaries_and_mm_limits(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            img_path = Path(tmpdir) / "sample.png"
            img_path.write_bytes(_make_png_bytes(64, 64))
            configure_media_url_security(allow_local_files=False)
            for ref in ({"path": str(img_path)}, f"file://{img_path}", str(img_path)):
                with self.assertRaises(ValueError):
                    _load_media_bytes(ref, "image")

            configure_media_url_security(
                allow_local_files=True, allowed_local_media_paths=[tmpdir]
            )
            self.assertEqual(
                len(_load_media_bytes({"path": str(img_path)}, "image")),
                img_path.stat().st_size,
            )

        with self.assertRaisesRegex(ValueError, "Unsupported image URI scheme"):
            _load_media_bytes("ftp://example.com/a.png", "image")

        png_url = f"data:image/png\x3bbase64,{base64.b64encode(_make_png_bytes(64, 64)).decode('ascii')}"
        with self.assertRaisesRegex(ValueError, "exceeds limit 1"):
            self.encoder.encode_payload(
                {
                    "state": "Two images",
                    "images": [png_url, png_url],
                    "questions": {"q": {"type": "noul", "instructions": "Same?"}},
                },
                server_max_tokens=4096,
                mm_limits={"image": 1},
            )

        from sglang.srt.entrypoints.systemone import sensenova_decision as sd_mod

        orig_decode = sd_mod._decode_structured_image
        decode_calls = 0

        def _counting_decode(src: str):
            nonlocal decode_calls
            decode_calls += 1
            return orig_decode(src)

        raw_png_b64 = base64.b64encode(_make_png_bytes(256, 256)).decode("ascii")
        with (
            patch.object(
                sd_mod, "_decode_structured_image", side_effect=_counting_decode
            ),
            self.assertRaisesRegex(ValueError, "Images alone exceed the limit"),
        ):
            self.encoder.encode_payload(
                {
                    "state": {"photos": ["IMG_1"] * 32},
                    "assets": {
                        "IMG_1": {
                            "type": "image",
                            "format": "png",
                            "data_base64": raw_png_b64,
                        }
                    },
                    "questions": {"q": {"type": "noul", "instructions": "Same?"}},
                },
                server_max_tokens=200,
            )
        self.assertLess(decode_calls, 32)

        orig_video_decode = sd_mod._decode_image
        video_decode_calls = 0

        def _counting_video_decode(src, *, video_frame=False):
            nonlocal video_decode_calls
            video_decode_calls += 1
            return orig_video_decode(src, video_frame=video_frame)

        big_frame_url = f"data:image/png\x3bbase64,{raw_png_b64}"
        with (
            patch.object(sd_mod, "_decode_image", side_effect=_counting_video_decode),
            patch.object(
                _FakeVideoProcessor,
                "__call__",
                side_effect=AssertionError(
                    "video_processor should not run on over-limit video"
                ),
            ),
            self.assertRaisesRegex(ValueError, "exceeding the server limit"),
        ):
            self.encoder.encode_payload(
                {
                    "state": "Long clip",
                    "videos": [
                        {
                            "frames": [big_frame_url] * 16,
                            "timestamps": [float(i) for i in range(16)],
                            "duration": 20.0,
                        }
                    ],
                    "questions": {
                        "evt": {
                            "type": "temporal_grounding",
                            "instructions": "When?",
                        }
                    },
                },
                server_max_tokens=32,
            )
        self.assertEqual(video_decode_calls, 1)

    def test_serving_validation_route_refusals_and_roundtrip_formatting(self):
        with self.assertRaises(ValidationError):
            SenseNovaDecisionRequest.model_validate(
                {
                    "state": "x",
                    "temperature": 0.5,
                    "questions": {"q": {"type": "noul", "instructions": "ok?"}},
                }
            )

        server_args = ServerArgs(model_path="dummy", device="cuda")
        publish(server_args, role="test")
        model_config = SimpleNamespace(
            hf_config=self.hf_config,
            decision_config=None,
            joint_head_config=None,
            pointer_head=None,
            sensenova_decision_config=self.sidecar,
        )
        tm = SimpleNamespace(
            server_args=server_args,
            model_config=model_config,
            tokenizer=self.tokenizer,
            mm_processor=SimpleNamespace(_processor=self.fake_processor),
            is_generation=False,
            max_req_input_len=4096,
            served_model_name="sensenova-test",
        )
        chat_serving = SimpleNamespace(
            tokenizer_manager=tm,
            template_manager=SimpleNamespace(
                suggested_reasoning_parser=None,
                reasoning_config=None,
                chat_template_name=None,
            ),
            default_chat_template_kwargs={},
            chat_encoding_spec=None,
            _prompt_text_round_trip_is_lossy=False,
            reasoning_parser=None,
        )

        decisions_serving = OpenAIServingDecisions(chat_serving, question_encoder=None)
        self.assertIn(
            "does not serve SenseNova-Decision",
            decisions_serving._validate_request(
                SimpleNamespace(
                    read_kwargs=None,
                    model="sensenova-test",
                    images=[],
                    return_prompt_token_ids=False,
                    prompt_format_version=None,
                    chat_template_kwargs={},
                )
            ),
        )

        serving = SystemOneServing(chat_serving, question_encoder=None)
        for bad_body, needle in (
            (
                {
                    "model": "sensenova-test:adapter",
                    "state": "hi",
                    "questions": {"q": {"type": "noul", "instructions": "ok?"}},
                },
                "LoRA adapter",
            ),
            (
                {
                    "state": "hi",
                    "chat_template_kwargs": {"enable_thinking": True},
                    "questions": {"q": {"type": "noul", "instructions": "ok?"}},
                },
                "chat_template_kwargs",
            ),
            (
                {
                    "state": "hi",
                    "images": ["a"],
                    "videos": ["b"],
                    "questions": {"q": {"type": "noul", "instructions": "ok?"}},
                },
                "array of images or a single video",
            ),
            (
                {
                    "state": "hi",
                    "read_kwargs": {"k": "v"},
                    "questions": {"q": {"type": "noul", "instructions": "ok?"}},
                },
                "read_kwargs",
            ),
        ):
            req = SenseNovaDecisionRequest.model_validate(bad_body)
            self.assertIn(needle, serving._validate_request(req))

        tm_validator = SimpleNamespace(
            model_config=model_config,
            max_req_input_len=16,
        )
        with self.assertRaisesRegex(ValueError, "/v1/systemone"):
            TokenizerManager._validate_joint_schema_request(
                tm_validator, GenerateReqInput(text="hi"), [1, 2, 3]
            )
        with self.assertRaisesRegex(ValueError, "/v1/systemone"):
            TokenizerManager._validate_joint_schema_request(
                tm_validator, EmbeddingReqInput(text="hi"), [1, 2, 3]
            )
        TokenizerManager._validate_joint_schema_request(
            tm_validator,
            EmbeddingReqInput(text="hi", rid=f"{HEALTH_CHECK_RID_PREFIX}1"),
            [1, 2],
        )
        with self.assertRaisesRegex(ValueError, "at most"):
            TokenizerManager._validate_joint_schema_request(
                tm_validator,
                EmbeddingReqInput(input_ids=[1] * 20, decision_layout=[0, 2]),
                [1] * 20,
            )

        async def _fake_generate(req, raw_request):
            yield {
                "embedding": [2.0, 0.0],
                "meta_info": {"prompt_tokens": len(req.input_ids)},
            }

        tm.generate_request = _fake_generate
        ok_req = SenseNovaDecisionRequest.model_validate(
            {
                "model": "jev-latest",
                "state": "Service outage",
                "questions": {
                    "urgent": {
                        "type": "noul",
                        "instructions": "Is this urgent?",
                    }
                },
            }
        )
        resp = asyncio.run(serving._answer_sensenova(ok_req, None))
        body = json.loads(resp.body)
        self.assertEqual(body["model"], "sensenova-test")
        self.assertEqual(body["usage"]["output_tokens"], 0)
        self.assertGreater(body["answers"]["urgent"]["noul"], 0.8)

        bbox_ans = format_localization_answer([0.75, 0.5, 0.25, 0.125, 0.875], None)
        self.assertEqual(
            bbox_ans["bbox"], {"x1": 0.25, "y1": 0.125, "x2": 0.75, "y2": 0.5}
        )
        temp_ans = format_localization_answer([0.75, 0.25, 0.85], 10.0)
        self.assertEqual(temp_ans["segment"], [2.5, 7.5])
        cls_ans = format_classification_answer(
            "choice", ["a", "b"], [3.0, 1.0], {"a": "A", "b": "B"}
        )
        self.assertEqual(cls_ans["choice"], "a")
        with self.assertRaisesRegex(RuntimeError, "classification logits"):
            format_classification_answer("choice", ["a", "b"], [float("nan"), 1.0], {})
        with self.assertRaisesRegex(RuntimeError, "localization prediction"):
            format_localization_answer([0.1, float("inf"), 0.5], 10.0)


if __name__ == "__main__":
    unittest.main()
