"""The Rust-MM launch gate's family selection.

``RUST_MM_FAMILIES`` decides which models the Rust pipeline serves;
for everything else ``rust_mm_family_for`` must return ``None``, which
``RustServer.launch`` serves with the Python processor.
"""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from transformers import (
    Glm5NextImageProcessor,
    Llama4ImageProcessor,
    PreTrainedTokenizerFast,
    ProcessorMixin,
    Qwen2VLImageProcessor,
    Qwen3VLVideoProcessor,
)

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt.environ import envs
from sglang.srt.managers.multimodal_processor import (  # noqa: E402
    get_mm_processor_cls,
    import_processors,
)
from sglang.srt.runtime_context import publish
from sglang.srt.rust_server.multimodal import (  # noqa: E402
    RustMmAudioSpec,
    RustMmModelDirSpec,
    RustMmNemotronSpec,
    RustMmProcessor,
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


def _host(*, model_path, hf_config, processor, tokenizer_path="dummy", **server_args):
    publish(
        ServerArgs(
            model_path="dummy",
            tokenizer_path=tokenizer_path,
            model_impl="sglang",
            **server_args,
        ),
        role="tokenizer",
    )
    host = RustMmProcessor.__new__(RustMmProcessor)
    host.model_config = SimpleNamespace(model_path=model_path, hf_config=hf_config)
    host.server_args = SimpleNamespace(revision="r1")
    host._processor = processor
    return host


def glm5_next_host(**server_args):
    return _host(
        model_path="zai-org/GLM-5.3-Flash",
        hf_config=SimpleNamespace(
            architectures=["Glm5NextForConditionalGeneration"],
            model_type="glm5_next",
            image_token_id=1,
            video_token_id=2,
        ),
        processor=SimpleNamespace(image_processor=Glm5NextImageProcessor()),
        **server_args,
    )


def nemotron_host(**server_args):
    ids = {"<image>": 18, "<img>": 19, "</img>": 20}
    preprocessor_config = {
        "video_target_num_patches": 1024,
        "video_maintain_aspect_ratio": True,
    }
    image_processor_class = type(
        "NemotronH_Omni_Reasoning_V3ImageProcessor",
        (),
        {"to_dict": lambda self: preprocessor_config},
    )
    return _host(
        model_path="nvidia/Nemotron-VL",
        hf_config=SimpleNamespace(
            architectures=["NemotronH_Omni_Reasoning_V3"],
            model_type="nemotron_h_omni",
            img_context_token="<image>",
            img_start_token="<img>",
            img_end_token="</img>",
            # vision_config has no video size; preprocessor_config.json says 1024.
            video_target_num_patches=0,
            video_maintain_aspect_ratio=True,
            dynamic_resolution=True,
            video_pruning_rate=0.7,
            patch_size=16,
            downsample_ratio=0.5,
        ),
        processor=Mock(
            spec=ProcessorMixin,
            image_processor=image_processor_class(),
            tokenizer=SimpleNamespace(convert_tokens_to_ids=ids.__getitem__),
        ),
        **server_args,
    )


def deepseek_v41_host(**server_args):
    return _host(
        model_path="deepseek-ai/DeepSeek-V4.1",
        hf_config=SimpleNamespace(
            architectures=["DeepseekV4ForCausalLM"],
            model_type="deepseek_v41",
            image_token_id=129264,
        ),
        # The checkpoint's processor is its tokenizer, with no image processor.
        processor=SimpleNamespace(),
        **server_args,
    )


def inkling_host(**server_args):
    return _host(
        model_path="thinkingmachines/Inkling-Small",
        hf_config=SimpleNamespace(
            architectures=["InklingForConditionalGeneration"],
            model_type="inkling_mm_model",
            vision_config=SimpleNamespace(decoder_dmodel=4096),
            audio_config=SimpleNamespace(decoder_dmodel=None),
        ),
        processor=SimpleNamespace(),
        **server_args,
    )


def muse_spark_host(**server_args):
    # The checkpoint's ids; SGLang loads only this tokenizer, with no image processor.
    vocab = {
        "[UNK]": 0,
        "<|image_start|>": 200080,
        "<|image_end|>": 200081,
        "<|video|>": 200091,
        "<|patch|>": 200092,
        "<|audio|>": 200038,
        "<|soft_audio_start|>": 201463,
        "<|soft_audio_end|>": 201464,
    }
    return _host(
        model_path="amd/Muse-Spark-Open-816B-A42B-Quark-MXFP4",
        hf_config=SimpleNamespace(
            architectures=["MuseSparkForConditionalGeneration"],
            model_type="muse_spark",
            image_token_id=1,
            video_token_id=2,
        ),
        processor=PreTrainedTokenizerFast(
            tokenizer_object=Tokenizer(WordLevel(vocab, unk_token="[UNK]")),
            unk_token="[UNK]",
        ),
        **server_args,
    )


def kimi_k25_host(**server_args):
    # The checkpoint's remote-code image processor.
    image_processor = type("KimiK25VisionProcessor", (), {})()
    return _host(
        model_path="moonshotai/Kimi-K2.5",
        hf_config=SimpleNamespace(
            architectures=["KimiK25ForConditionalGeneration"],
            model_type="kimi_k25",
            media_placeholder_token_id=163605,
        ),
        processor=SimpleNamespace(image_processor=image_processor),
        **server_args,
    )


def llama4_host(**server_args):
    return _host(
        model_path="meta-llama/Llama-4-Scout-17B-16E-Instruct",
        hf_config=SimpleNamespace(
            architectures=["Llama4ForConditionalGeneration"],
            model_type="llama4",
            image_token_index=200092,
            boi_token_index=200080,
            eoi_token_index=200081,
        ),
        processor=SimpleNamespace(image_processor=Llama4ImageProcessor()),
        **server_args,
    )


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

    def test_python_only_families_match_no_rust_family(self):
        """Kimi-K3 and K3.1 serve video and Gemma 4 declares a video token, which no
        Rust spec takes; the Inkling 2 Rust spec plans tokens but builds no pixels."""
        for architecture, model_type in (
            ("KimiK3ForConditionalGeneration", "kimi_k3"),
            ("KimiK31ForConditionalGeneration", "kimi_k31"),
            ("Gemma4ForConditionalGeneration", "gemma4"),
            ("Inkling2ForConditionalGeneration", "inkling2"),
            ("Inkling2LoopForConditionalGeneration", "inkling2_loop"),
        ):
            with self.subTest(model_type=model_type):
                cls = processor_cls_for(architecture, model_type)
                self.assertIsNone(rust_mm_family_for(cls, model_type))

    def test_qwen3_vl_video_rule_launches_with_video(self):
        """Every model that inherits Qwen3-VL's video rule, with HF's default
        processors and no `--mm-process-config`, must keep video on; the gate
        otherwise drops to image-only with only a warning. Qwen2.5-VL places
        video differently and must stay image-only."""
        cases = (
            ("Qwen3VLForConditionalGeneration", "qwen3_vl", True),
            ("Qwen3VLMoeForConditionalGeneration", "qwen3_vl_moe", True),
            ("Qwen3_5ForConditionalGeneration", "qwen3_5", True),
            ("Qwen3_5MoeForConditionalGeneration", "qwen3_5_moe", True),
            ("Qwen4ExpForConditionalGeneration", "qwen4_exp", True),
            ("Qwen2_5_VLForConditionalGeneration", "qwen2_5_vl", False),
        )
        for architecture, model_type, video in cases:
            with self.subTest(model_type=model_type):
                host = _host(
                    model_path="dummy",
                    hf_config=SimpleNamespace(
                        architectures=[architecture],
                        model_type=model_type,
                        image_token_id=1,
                        video_token_id=2,
                        vision_start_token_id=3,
                        vision_end_token_id=4,
                    ),
                    processor=SimpleNamespace(
                        image_processor=Qwen2VLImageProcessor(patch_size=16),
                        video_processor=Qwen3VLVideoProcessor(),
                    ),
                )
                spec = host.resolve_spec()
                self.assertIsNotNone(spec)
                self.assertEqual(spec.video is not None, video)
                if video:
                    self.assertEqual(spec.video.video_token_id, 2)

    def test_model_dir_families_refuse_processor_overrides(self):
        """Rust re-reads the processor settings and config.json next to --model-path,
        so an override of what Python reads from them must take the Python processor."""
        override = "json_model_override_args"
        cases = (
            (glm5_next_host, "mm_process_config", {"video": {"fps": 1}}, True),
            (glm5_next_host, "tokenizer_path", "other", True),
            (glm5_next_host, override, '{"image_token_id": 5}', True),
            (glm5_next_host, override, '{"rope_theta": 1.0}', False),
            (nemotron_host, override, '{"patch_size": 14}', True),
            # Rust takes the EVS pruning rate from Python.
            (nemotron_host, override, '{"video_pruning_rate": 0.0}', False),
            (deepseek_v41_host, override, '{"vision_max_n_token": 64}', True),
            (inkling_host, override, '{"image_token_id": 5}', True),
            # Neither side reads config.json's image_token_id: both take <|patch|>.
            (muse_spark_host, override, '{"image_token_id": 5}', False),
            (kimi_k25_host, override, '{"media_placeholder_token_id": 5}', True),
            # Both names set the one id.
            (llama4_host, override, '{"image_token_id": 5}', True),
        )
        for host, name, value, refused in cases:
            with self.subTest(host=host.__name__, **{name: value}):
                spec = host(**{name: value}).resolve_spec()
                self.assertEqual(spec is None, refused)

    def test_model_dir_specs_carry_the_python_processor_ids(self):
        """The drain hands the scheduler the ids the family's Python processor does, not
        always hf_config's: GLM's video token is its image token, Inkling's image token
        is the renderer's, and Muse Spark's ids come from its tokenizer."""
        cases = (
            (glm5_next_host, "aten_u8", dict(image_token_id=1, video_token_id=1)),
            (deepseek_v41_host, "pil", dict(image_token_id=129264)),
            (inkling_host, "pil", dict(image_token_id=-101)),
            (
                muse_spark_host,
                "pil",
                dict(
                    image_token_id=200092,
                    video_token_id=200091,
                    vision_start_token_id=200080,
                    vision_end_token_id=200081,
                    audio_token_id=200038,
                    audio_start_id=201463,
                    audio_end_id=201464,
                ),
            ),
            (kimi_k25_host, "pil", dict(image_token_id=163605)),
            (
                llama4_host,
                "aten_u8",
                dict(
                    image_token_id=200092,
                    vision_start_token_id=200080,
                    vision_end_token_id=200081,
                ),
            ),
        )
        for make_host, resample, ids in cases:
            family = make_host.__name__.removesuffix("_host")
            with self.subTest(family=family):
                host = make_host()
                self.assertEqual(
                    host.resolve_spec(),
                    RustMmModelDirSpec(
                        family=family,
                        feature_shm=False,
                        model_path=host.model_config.model_path,
                        revision="r1",
                        resample=resample,
                        **ids,
                    ),
                )

    def test_nemotron_tile_path_takes_no_rust_pipeline(self):
        """``dynamic_resolution`` off (a ``--json-model-override-args`` override)
        selects Python's tile path, which Rust does not serve; the checkpoint
        files Rust reads still say dynamic, so Rust would build other features."""
        host = nemotron_host()
        host.model_config.hf_config.dynamic_resolution = False
        self.assertIsNone(host.resolve_spec())

    def test_nemotron_spec_takes_the_python_processor_values(self):
        """NanoNemotronVLImageProcessor hands the scheduler the <image> id as the video
        token too, budgets images by --context-length (8192 unset), takes the video size
        from preprocessor_config.json when hf_config has none, and samples video at
        hf_config's desired_fps and max_frames (2 and 128 unset)."""
        cases = (
            (16384, 16384, {}, 2, 128),
            (None, 8192, {"desired_fps": 1, "max_frames": 64}, 1, 64),
        )
        for context_length, max_model_len, sampling, desired_fps, max_frames in cases:
            host = nemotron_host(context_length=context_length)
            vars(host.model_config.hf_config).update(sampling)
            spec = host.resolve_spec()
            self.assertEqual(
                spec,
                RustMmModelDirSpec(
                    family="nemotron_vl",
                    feature_shm=False,
                    model_path="nvidia/Nemotron-VL",
                    revision="r1",
                    resample="pil",
                    image_token_id=18,
                    video_token_id=18,
                    vision_start_token_id=19,
                    vision_end_token_id=20,
                    nemotron=RustMmNemotronSpec(
                        max_model_len=max_model_len,
                        video_target_num_patches=1024,
                        video_maintain_aspect_ratio=True,
                        video_pruning_rate=0.7,
                        desired_fps=desired_fps,
                        max_frames=max_frames,
                        token_side_pixels=32,
                    ),
                ),
            )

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

    def test_inkling_without_a_vision_tower_takes_the_python_processor(self):
        """InklingMultimodalProcessor serves an Inkling checkpoint with no
        vision tower as text; dynamo-multimodal refuses to build its spec."""
        host = inkling_host()
        host.model_config.hf_config.vision_config.decoder_dmodel = None
        self.assertIsNone(host.resolve_spec())


if __name__ == "__main__":
    unittest.main()
