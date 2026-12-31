"""The Rust-MM launch gate's family selection.

``RUST_MM_FAMILIES`` decides which models the Rust pipeline serves;
for everything else ``rust_mm_family_for`` must return ``None``, which
``RustServer.launch`` turns into a hard launch error. Pins that non-Qwen
multimodal models — Inkling being the in-tree case — keep their Python
processor and never match a Rust family, so growing the registry cannot
silently reroute them.
"""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

from transformers import (
    Qwen2VLImageProcessor,
    Qwen2VLImageProcessorPil,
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
        self.assertEqual(spec.resample, "aten_u8")
        # `--image-processor-backend pil` resizes with other weights.
        host._processor.image_processor = Qwen2VLImageProcessorPil(patch_size=16)
        self.assertEqual(host.resolve_spec().resample, "pil")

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


if __name__ == "__main__":
    unittest.main()
