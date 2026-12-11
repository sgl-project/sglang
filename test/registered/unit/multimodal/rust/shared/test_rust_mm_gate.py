"""The Rust-MM launch gate's family selection.

``RUST_MM_FAMILIES`` decides which models the Rust pipeline serves;
for everything else ``rust_mm_family_for`` must return ``None``, which
``RustServer.launch`` turns into a hard launch error. Pins that non-Qwen
multimodal models — Inkling being the in-tree case — keep their Python
processor and never match a Rust family, so growing the registry cannot
silently reroute them.

It also pins what ``resolve_media_settings`` reports per processor: the steps
SGLang runs beyond the checkpoint's processor files, which a router needs to
count media tokens as SGLang does. A step that no rule states must report
``inexact``.
"""

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from transformers import Qwen2VLImageProcessor, Qwen3VLVideoProcessor

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt.environ import envs
from sglang.srt.managers.multimodal_processor import (  # noqa: E402
    get_mm_processor_cls,
    import_processors,
)
from sglang.srt.multimodal.processors.glm4v import Glm4vImageProcessor  # noqa: E402
from sglang.srt.multimodal.processors.nano_nemotron_vl import (  # noqa: E402
    NanoNemotronVLImageProcessor,
)
from sglang.srt.multimodal.processors.qwen_vl import QwenVLImageProcessor  # noqa: E402
from sglang.srt.multimodal.token_space_mm_process.models.qwen_vl import (  # noqa: E402
    QwenTokenSpaceProcessStrategy,
    QwenTokenSpaceServingSpec,
)
from sglang.srt.multimodal.token_space_mm_process.serving_processor import (  # noqa: E402
    TokenSpaceSGLangProcessor,
)
from sglang.srt.runtime_context import publish
from sglang.srt.rust_server.media_settings import (  # noqa: E402
    resolve_media_settings,
)
from sglang.srt.rust_server.multimodal import (  # noqa: E402
    RustMmAudioSpec,
    RustMmProcessor,
    RustMmSpec,
    rust_mm_family_for,
)
from sglang.srt.server_args import ServerArgs

register_cpu_ci(est_time=14, suite="base-a-test-cpu")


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


EXACT = {"inexact": False}
INEXACT = {"inexact": True}
QWEN_SELECT = {
    "kind": "select",
    "rule": "uniform",
    "params": {
        "fps": 2.0,
        "min_frames": 4,
        "max_frames": 768,
        "count": {"floor_to_factor": 2},
        "rounding": "trunc_f64_unique",
    },
}
QWEN_FIT = {
    "kind": "fit",
    "rule": "clip_pixel_budget",
    "params": {
        "factor": 28,
        "min_pixels": 100352,
        "max_pixels": 602112,
        "total_pixels": 90316800,
        "frame_factor": 2,
    },
}
QWEN_TOKEN_SPACE = TokenSpaceSGLangProcessor.for_strategy_and_serving_spec(
    QwenTokenSpaceProcessStrategy, QwenTokenSpaceServingSpec
)
QWEN3_PROCESSOR = SimpleNamespace(
    video_processor=SimpleNamespace(patch_size=16, merge_size=2)
)
RUST_IMAGE_ONLY = RustMmSpec(
    family="qwen_vl",
    feature_shm=False,
    image_token_id=1,
    patch_size=16,
    merge_size=2,
    temporal_patch_size=2,
    min_pixels=1,
    max_pixels=2,
    image_mean=(0.5,) * 3,
    image_std=(0.5,) * 3,
    resample="pil",
    vision_start_token_id=None,
    vision_end_token_id=None,
    video_token_id=None,
    video=None,
)


def settings(*, image=EXACT, video=EXACT, audio=INEXACT):
    return {
        modality: {**value, "spec_patch": {}}
        for modality, value in (("image", image), ("video", video), ("audio", audio))
    }


def resolve(
    processor_cls,
    processor=None,
    *,
    files=None,
    mm_process_config=None,
    hf_config=None,
    mm_spec=None,
):
    with tempfile.TemporaryDirectory() as model_path:
        for name, body in (files or {"preprocessor_config.json": {}}).items():
            Path(model_path, name).write_text(json.dumps(body))
        model_config = SimpleNamespace(
            hf_config=hf_config or SimpleNamespace(model_type="qwen3_vl"),
            model_path=model_path,
            revision=None,
        )
        with (
            patch(
                "sglang.srt.managers.multimodal_processor.get_mm_processor_cls",
                return_value=processor_cls,
            ),
            patch(
                "sglang.srt.rust_server.media_settings.get_mm",
                return_value=SimpleNamespace(mm_process_config=mm_process_config),
            ),
        ):
            result = resolve_media_settings(
                model_config=model_config, processor=processor, mm_spec=mm_spec
            )
    return None if result is None else json.loads(result)


class TestResolveMediaSettings(CustomTestCase):
    def test_a_patch_lands_on_the_file_that_holds_the_config(self):
        image = {"max_pixels": 1003520}
        video = {"do_resize": True}
        config = {"image": image, "video": video}
        cases = {
            "processor_config.json sections": (
                {
                    "processor_config.json": {
                        "image_processor": {},
                        "video_processor": {},
                    }
                },
                {"processor_config.json": {"image_processor": image}},
                {"processor_config.json": {"video_processor": video}},
            ),
            "a dedicated video file": (
                {
                    "processor_config.json": {"processor_class": "P"},
                    "preprocessor_config.json": {},
                    "video_preprocessor_config.json": {},
                },
                {"preprocessor_config.json": image},
                {"video_preprocessor_config.json": video},
            ),
            "one shared file": (
                {"preprocessor_config.json": {}},
                {"preprocessor_config.json": image},
                {"preprocessor_config.json": video},
            ),
        }
        for name, (files, image_patch, video_patch) in cases.items():
            with self.subTest(name):
                self.assertEqual(
                    resolve(
                        QwenVLImageProcessor, files=files, mm_process_config=config
                    ),
                    settings(
                        image={"config_patches": image_patch, **EXACT},
                        video={
                            "config_patches": video_patch,
                            "stages": [QWEN_SELECT, QWEN_FIT],
                            **EXACT,
                        },
                    ),
                )

    def test_qwen_video(self):
        bounded = {"fps": 1, "min_frames": 3, "max_frames": 63.5, "max_pixels": 50176}
        cases = {
            "defaults": (dict(), {"stages": [QWEN_SELECT, QWEN_FIT], **EXACT}),
            "host keys feed the stages, not the patch": (
                dict(mm_process_config={"video": bounded}),
                {
                    "stages": [
                        {
                            **QWEN_SELECT,
                            "params": {
                                **QWEN_SELECT["params"],
                                "fps": 1.0,
                                "min_frames": 3,
                                "max_frames": 63,
                            },
                        },
                        {
                            **QWEN_FIT,
                            "params": {**QWEN_FIT["params"], "max_pixels": 50176},
                        },
                    ],
                    **EXACT,
                },
            ),
            "fixed frame count": (
                dict(mm_process_config={"video": {"nframes": 16}}),
                INEXACT,
            ),
            "rust pipeline without video": (dict(mm_spec=RUST_IMAGE_ONLY), INEXACT),
        }
        for name, (kwargs, video) in cases.items():
            with self.subTest(name):
                self.assertEqual(
                    resolve(QwenVLImageProcessor, **kwargs), settings(video=video)
                )

    def test_qwen3_token_space_route_rounds_on_the_patch_grid(self):
        qwen3 = {
            "stages": [
                {
                    **QWEN_SELECT,
                    "params": {**QWEN_SELECT["params"], "rounding": "round_f32"},
                },
                {
                    **QWEN_FIT,
                    "params": {
                        "factor": 32,
                        "min_pixels": 131072,
                        "max_pixels": 786432,
                        "total_pixels": 117964800.0,
                        "frame_factor": 2,
                    },
                },
            ],
            **EXACT,
        }
        self.assertEqual(
            resolve(QWEN_TOKEN_SPACE, QWEN3_PROCESSOR), settings(video=qwen3)
        )
        self.assertEqual(
            resolve(
                QWEN_TOKEN_SPACE,
                QWEN3_PROCESSOR,
                hf_config=SimpleNamespace(model_type="qwen2_5_vl"),
            ),
            settings(video={"stages": [QWEN_SELECT, QWEN_FIT], **EXACT}),
        )

    def test_glm_video(self):
        flash = SimpleNamespace(video_processor=SimpleNamespace(fps=2, max_frames=2048))
        glm4v = SimpleNamespace(video_processor=SimpleNamespace(fps=2))
        capped = SimpleNamespace(
            video_processor=SimpleNamespace(
                fps=2, max_frames=2048, max_image_tokens=1024
            )
        )
        walk = {
            "kind": "select",
            "rule": "rate_walk",
            "params": {
                "fps": 2.0,
                "max_frames": 2048,
                "step_divisor": 1,
                "sparse_clip": "walk",
            },
        }
        cases = {
            "a frame cap walks the clip": (flash, None, {"stages": [walk], **EXACT}),
            "the checkpoint's sampler": (glm4v, None, EXACT),
            "the checkpoint's sampler at another rate": (
                glm4v,
                {"fps": 1},
                {"config_patches": {"preprocessor_config.json": {"fps": 1}}, **EXACT},
            ),
            "a token budget": (glm4v, {"max_tokens_per_frame": 256}, INEXACT),
            "a checkpoint token cap resizes the frames first": (capped, None, INEXACT),
        }
        for name, (processor, video_config, video) in cases.items():
            with self.subTest(name):
                self.assertEqual(
                    resolve(
                        Glm4vImageProcessor,
                        processor,
                        mm_process_config={"video": video_config or {}},
                    ),
                    settings(video=video),
                )

    def test_nemotron_vl_video(self):
        def nemotron(rate):
            return resolve(
                NanoNemotronVLImageProcessor,
                SimpleNamespace(),
                hf_config=SimpleNamespace(model_type="x", video_pruning_rate=rate),
            )

        pruning = {"kind": "reduce", "rule": "token_pruning", "params": {"rate": 0.5}}
        self.assertEqual(nemotron(0.0), settings(video=INEXACT))
        self.assertEqual(
            nemotron(0.5), settings(video={"stages": [pruning], **INEXACT})
        )

    def test_an_unlisted_processor_states_nothing(self):
        self.assertEqual(
            resolve(type("Processor", (), {})),
            settings(image=INEXACT, video=INEXACT),
        )
        self.assertIsNone(resolve(None))


if __name__ == "__main__":
    unittest.main()
