"""The Rust-MM launch gate's family selection.

``RUST_MM_FAMILIES`` decides which models the Rust pipeline serves;
for everything else ``rust_mm_family_for`` must return ``None``, which
``RustServer.launch`` turns into a hard launch error. Pins that non-Qwen
multimodal models — Inkling being the in-tree case — keep their Python
processor and never match a Rust family, so growing the registry cannot
silently reroute them.
"""

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from transformers import Qwen2VLImageProcessor, Qwen3VLVideoProcessor
from transformers.models.qwen2_vl import Qwen2VLVideoProcessor

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt.environ import envs
from sglang.srt.managers.multimodal_processor import (  # noqa: E402
    get_mm_processor_cls,
    import_processors,
)
from sglang.srt.multimodal.token_space_mm_process import registry  # noqa: E402
from sglang.srt.runtime_context import publish
from sglang.srt.rust_server.media_settings import resolve_media_settings  # noqa: E402
from sglang.srt.rust_server.multimodal import (  # noqa: E402
    RustMmAudioSpec,
    RustMmProcessor,
    RustMmSpec,
    rust_mm_family_for,
)
from sglang.srt.server_args import ServerArgs

register_cpu_ci(est_time=11, suite="base-a-test-cpu")


def processor_cls_for(architecture, model_type):
    """Through the production selection, as `resolve_spec` calls it."""
    hf_config = SimpleNamespace(architectures=[architecture], model_type=model_type)
    # `model_impl` is read from the bags now, so it has to be published rather
    # than handed over on a stand-in.
    publish(ServerArgs(model_path="dummy", model_impl="sglang"), role="tokenizer")
    return get_mm_processor_cls(hf_config)


class TestRustMmGate(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        import_processors("sglang.srt.multimodal.processors")

    def test_family_requires_both_processor_and_model_type(self):
        qwen = processor_cls_for("Qwen2_5_VLForConditionalGeneration", "qwen2_5_vl")
        self.assertIsNone(rust_mm_family_for(qwen, "inkling_model"))
        # Identity, not name: an override class must not match (the
        # SGLANG_EXTERNAL_MM_PROCESSOR_PACKAGE contract).
        impostor = type("QwenVLImageProcessor", (), {})
        self.assertIsNone(rust_mm_family_for(impostor, "qwen2_5_vl"))

    def test_qwen3_vl_defaults_launch_with_video(self):
        """Qwen3-VL with HF's default processors and no `--mm-process-config`
        must keep video on; the gate otherwise drops to image-only with only a
        warning when it cannot read the video settings."""
        publish(ServerArgs(model_path="dummy", model_impl="sglang"), role="tokenizer")
        host = RustMmProcessor.__new__(RustMmProcessor)
        host.model_config = SimpleNamespace(
            hf_config=SimpleNamespace(
                architectures=["Qwen3VLForConditionalGeneration"],
                model_type="qwen3_vl",
                image_token_id=1,
                video_token_id=2,
                vision_start_token_id=3,
                vision_end_token_id=4,
            )
        )
        host._processor = SimpleNamespace(
            image_processor=Qwen2VLImageProcessor(patch_size=16),
            video_processor=Qwen3VLVideoProcessor(),
        )
        spec = host.resolve_spec()
        self.assertIsNotNone(spec)
        self.assertIsNotNone(spec.video)

    def test_qwen3_asr_native_launch_requires_the_resolved_audio_contract(self):
        host = RustMmProcessor.__new__(RustMmProcessor)
        tokens = ["<|audio_pad|>", "<|audio_start|>", "<|audio_end|>"]
        token_by_id = dict(zip((32, 31, 33), tokens))
        tokenizer = SimpleNamespace(
            convert_tokens_to_ids=lambda _: [32, 31, 33],
            convert_ids_to_tokens=lambda ids: [token_by_id[i] for i in ids],
        )
        extractor = type("WhisperFeatureExtractor", (), {})()
        vars(extractor).update(
            sampling_rate=16_000,
            n_fft=400,
            hop_length=160,
            feature_size=128,
            n_samples=480_000,
            padding_value=0.0,
            padding_side="right",
            dither=0.0,
        )
        host._processor = SimpleNamespace(
            feature_extractor=extractor, tokenizer=tokenizer
        )
        thinker = SimpleNamespace(
            audio_token_id=32, audio_start_token_id=31, audio_end_token_id=33
        )
        host.model_config = SimpleNamespace(
            hf_config=SimpleNamespace(
                architectures=["Qwen3ASRForConditionalGeneration"],
                model_type="qwen3_asr",
                thinker_config=thinker,
            )
        )
        publish(ServerArgs(model_path="dummy", model_impl="sglang"), role="tokenizer")
        parallel = SimpleNamespace(nnodes=1, tp_size=1, pp_size=1, num_dp_ranks=1)
        disagg = SimpleNamespace(disaggregation_mode="null")
        mm = SimpleNamespace(mm_process_config={})
        module = "sglang.srt.rust_server.multimodal"
        with (
            patch(f"{module}.get_parallel", return_value=parallel),
            patch(f"{module}.get_disagg", return_value=disagg),
            patch(f"{module}.get_mm", return_value=mm),
            envs.SGLANG_ENABLE_EXPERIMENTAL_RUST_AUDIO.override(True),
        ):
            spec = host.resolve_spec()
            self.assertIsInstance(spec, RustMmAudioSpec)
            self.assertEqual((spec.audio_token_id, spec.max_frames), (32, 480_000))
            for obj, field, value, reason in (
                (parallel, "tp_size", 2, "single-rank"),
                (disagg, "disaggregation_mode", "prefill", "unified"),
                (mm, "mm_process_config", {"audio": {}}, "--mm-process-config"),
                (extractor, "sampling_rate", 8000, "Whisper extractor"),
                (
                    tokenizer,
                    "convert_ids_to_tokens",
                    lambda _: ["unknown"],
                    "audio markers",
                ),
                (
                    tokenizer,
                    "convert_tokens_to_ids",
                    lambda _: [32, None, 33],
                    "audio markers",
                ),
                (thinker, "audio_token_id", 99, "token IDs differ"),
            ):
                with self.subTest(field=field), patch.object(obj, field, value):
                    with self.assertLogs(module, level="WARNING") as log:
                        self.assertIsNone(host.resolve_spec())
                    self.assertIn(reason, log.output[0])
            with (
                patch(
                    "sglang.srt.managers.multimodal_processor.get_mm_processor_cls",
                    return_value=object,
                ),
                self.assertLogs(module, level="WARNING") as log,
            ):
                self.assertIsNone(host.resolve_spec())
            self.assertIn("Python processor override", log.output[0])

            with envs.SGLANG_ENABLE_EXPERIMENTAL_RUST_AUDIO.override(False):
                self.assertIsNone(host.resolve_spec())


INEXACT = {"inexact": True}


def qwen_video(select=(), fit=()):
    select = {
        "fps": 2.0,
        "min_frames": 4,
        "max_frames": 768,
        "count": {"floor_to_factor": 2},
        "rounding": "trunc_f64_unique",
        **dict(select),
    }
    fit = {
        "min_pixels": 100352,
        "max_pixels": 602112,
        "total_pixels": 90316800,
        "factor": 28,
        "frame_factor": 2,
        **dict(fit),
    }
    stages = [
        {"kind": "select", "rule": "uniform", "params": select},
        {"kind": "fit", "rule": "clip_pixel_budget", "params": fit},
    ]
    return {"stages": stages, "inexact": False}


def qwen_processor(tokenizer_options=(), **processors):
    tokenizer = Mock(init_kwargs=dict(tokenizer_options))
    return Mock(tokenizer=tokenizer, **processors)


def resolve(
    arch="Qwen3VLForConditionalGeneration",
    *,
    processor=qwen_processor(video_processor=Qwen3VLVideoProcessor()),
    files=None,
    config=None,
    mm_spec=None,
    token_space=False,
    model_type="qwen3_vl",
    **fields,
):
    hf_config = SimpleNamespace(architectures=[arch], model_type=model_type, **fields)
    model_config = SimpleNamespace(hf_config=hf_config)
    with tempfile.TemporaryDirectory() as path:
        for name, body in (files or {}).items():
            Path(path, name).write_text(json.dumps(body))
        args = ServerArgs(
            model_path="dummy",
            model_impl="sglang",
            tokenizer_path=path,
            mm_process_config=config,
            enable_token_space_processor=token_space,
        )
        publish(args, role="tokenizer")
        settings = resolve_media_settings(
            model_config=model_config, processor=processor, mm_spec=mm_spec
        )
    settings = json.loads(settings)
    assert settings.pop("audio") == INEXACT
    return settings


class TestResolveMediaSettings(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        import_processors("sglang.srt.multimodal.processors")
        registry.register_token_space_models()

    def test_a_patch_lands_on_the_file_that_holds_the_config(self):
        image, video = {"max_pixels": 1003520}, {"do_resize": False}
        nested = {"image_processor": {}, "video_processor": {}}
        flat = {"processor_config.json": {}, "preprocessor_config.json": {}}
        video_file = "video_preprocessor_config.json"
        flat_image = {"preprocessor_config.json": image}
        cases = [
            (
                {"processor_config.json": nested},
                {"processor_config.json": {"image_processor": image}},
                {"processor_config.json": {"video_processor": video}},
            ),
            ({**flat, video_file: {}}, flat_image, {video_file: video}),
            (flat, flat_image, {"preprocessor_config.json": video}),
        ]
        config = {"image": image}
        for files, image_patch, video_patch in cases:
            with self.subTest(files=files):
                settings = resolve(files=files, config=config, token_space=True)
                expected = {"config_patches": image_patch, "inexact": False}
                self.assertEqual(settings["image"], expected)
                self.assertEqual(settings["video"]["config_patches"], video_patch)

    def test_qwen2_vl_has_the_sizes_of_the_loaded_processor(self):
        image_size = {"shortest_edge": 3136, "longest_edge": 1003520}
        video_size = {"shortest_edge": 3136, "longest_edge": 602112}
        settings = resolve(
            "Qwen2VLForConditionalGeneration",
            model_type="qwen2_vl",
            processor=qwen_processor(
                image_processor=Qwen2VLImageProcessor(size=image_size),
                video_processor=Qwen2VLVideoProcessor(size=video_size),
            ),
        )
        for modality, size in (("image", image_size), ("video", video_size)):
            patch = {"min_pixels": None, "max_pixels": None, "size": size}
            patches = {"preprocessor_config.json": patch}
            self.assertEqual(settings[modality]["config_patches"], patches)

    def test_qwen_video(self):
        # Above the token-space limit, which only that route applies.
        config = {"fps": 1, "max_pixels": 2000000}
        token_space_fit = {
            "min_pixels": 131072,
            "max_pixels": 786432,
            "total_pixels": 117964800.0,
            "factor": 32,
        }
        token_space_video = {
            "config_patches": {"preprocessor_config.json": {"do_resize": False}},
            **qwen_video({"fps": 1, "rounding": "round_f32"}, token_space_fit),
        }
        floor = {"min_pixels": 1000000, "max_pixels": 1050000}
        cases = [
            ({"token_space": True}, config, token_space_video),
            ({"token_space": True, "model_type": "qwen2_5_vl"}, {}, qwen_video()),
            ({}, config, qwen_video({"fps": 1}, {"max_pixels": 2000000})),
            ({}, {"min_pixels": 1000000}, qwen_video(fit=floor)),
            ({}, {"nframes": 16}, INEXACT),
            ({}, {"min_pixels": None}, INEXACT),
            ({}, {"max_pixels": 0.5}, INEXACT),
            ({}, {"fps": float("inf")}, INEXACT),
            ({"mm_spec": Mock(spec=RustMmSpec, video=None)}, {}, INEXACT),
            ({"processor": qwen_processor({"max_pixels": 401408})}, {}, INEXACT),
        ]
        for model, config, video in cases:
            with self.subTest(model=model, config=config):
                settings = resolve(config={"video": config}, **model)
                self.assertEqual(settings["video"], video)

    def test_glm_video(self):
        params = {"fps": 2, "max_frames": 640, "step_divisor": 1, "sparse_clip": "walk"}
        walk = {"kind": "select", "rule": "rate_walk", "params": params}
        patches = {"preprocessor_config.json": {"do_sample_frames": True, "fps": 1}}
        arch = "Glm4vForConditionalGeneration"
        cases = [
            ({"max_frames": 640}, {}, {"stages": [walk], "inexact": False}),
            ({}, {"fps": 1}, {"config_patches": patches, "inexact": False}),
            ({"max_tokens_per_frame": 256}, {}, INEXACT),
            ({"max_image_tokens": 1024}, {}, INEXACT),
        ]
        for checkpoint, config, video in cases:
            with self.subTest(checkpoint=checkpoint, config=config):
                processor = Mock(video_processor=SimpleNamespace(fps=2, **checkpoint))
                settings = resolve(arch, processor=processor, config={"video": config})
                expected = {"image": {"inexact": False}, "video": video}
                self.assertEqual(settings, expected)

    def test_nemotron_vl(self):
        pruning = {"kind": "reduce", "rule": "token_pruning", "params": {"rate": 0.5}}
        for rate, video in ((0.0, INEXACT), (0.5, {"stages": [pruning], **INEXACT})):
            with self.subTest(rate=rate):
                settings = resolve("NemotronH_Nano_VL_V2", video_pruning_rate=rate)
                self.assertEqual(settings, {"image": INEXACT, "video": video})

    def test_an_unlisted_processor_is_inexact(self):
        settings = resolve("InklingForConditionalGeneration")
        self.assertEqual(settings, {"image": INEXACT, "video": INEXACT})


if __name__ == "__main__":
    unittest.main()
