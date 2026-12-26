"""
Unit tests for audio rejection in TokenizerManager._tokenize_one_request.

A request carrying audio for a model whose config explicitly disables the
audio tower (audio_config present but null, e.g. a non-audio variant of a
multimodal family such as gemma-4-31B-it) must be rejected with a
per-request error at tokenization time. Without the guard, the audio items
reach the scheduler, where get_audio_feature() raises inside model.forward
and kills the scheduler process.

Also covers requests whose multimodal processor silently discards audio.
Text and images still pass tokenization, including image requests with empty
audio slots, and processors that produce audio items still accept audio.
"""

import asyncio
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, Mock, call, patch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt.managers.io_struct import GenerateReqInput  # noqa: E402
from sglang.srt.managers.req_types import (  # noqa: E402
    MultimodalDataItem,
    MultimodalProcessorOutput,
)
from sglang.srt.managers.tokenizer_manager import TokenizerManager  # noqa: E402
from sglang.srt.multimodal.modality import Modality  # noqa: E402
from sglang.srt.multimodal.transport.cuda_ipc import (  # noqa: E402
    CudaIpcTensorTransportProxy,
)

register_cpu_ci(est_time=2, suite="base-a-test-cpu")

_ABSENT = object()


def _make_mm_processor(declares_audio: bool):
    return SimpleNamespace(
        mm_tokens=SimpleNamespace(audio_token="<|audio|>" if declares_audio else None),
        prefer_tokenized_input=False,
        generates_input_ids_from_raw_prompt=False,
    )


def _make_tm(
    declares_audio: bool = True,
    audio_config=None,
    extra_config=None,
) -> TokenizerManager:
    # audio_config: None -> explicit null layout; _ABSENT -> attribute
    # missing; any other value -> audio tower present.
    hf_config = SimpleNamespace(architectures=["Gemma4ForConditionalGeneration"])
    if audio_config is not _ABSENT:
        hf_config.audio_config = audio_config
    for name, value in (extra_config or {}).items():
        setattr(hf_config, name, value)
    tm = TokenizerManager.__new__(TokenizerManager)
    tm.model_config = MagicMock()
    tm.model_config.hf_config = hf_config
    tm.served_model_name = "test-model"
    tm.mm_processor = _make_mm_processor(declares_audio)
    return tm


def _make_request(audio_data):
    return GenerateReqInput(input_ids=[1, 2, 3], audio_data=audio_data)


def _run_tokenize(tm, request, language_model_only=False, language_only=False):
    async def drive():
        with patch(
            "sglang.srt.managers.tokenizer_manager.get_disagg",
            return_value=SimpleNamespace(
                language_model_only=language_model_only,
                language_only=language_only,
                encoder_transfer_backend="zmq_to_scheduler",
                disaggregation_mode="null",
            ),
        ):
            return await tm._tokenize_one_request(request)

    return asyncio.run(drive())


def _stub_tokenize_pipeline(
    tm: TokenizerManager,
    sentinel: object,
    mm_output: MultimodalProcessorOutput | None = None,
) -> None:
    tm._validate_mm_limits = Mock()
    tm._normalize_mm_content_hashes = Mock()
    tm._validate_one_request = Mock()
    tm._create_tokenized_object = Mock(return_value=sentinel)
    if tm.mm_processor is not None:
        tm.mm_processor.process_mm_data_async = AsyncMock(return_value=mm_output)
        tm.mm_processor.finalize_cache_identities = Mock()


class TestAudioRejectionInTokenizeOneRequest(CustomTestCase):
    def test_audio_rejected_with_served_model_name(self):
        tm = _make_tm()
        tm._validate_one_request = Mock()
        request = _make_request(["x.wav"])

        with self.assertRaisesRegex(
            ValueError, "Audio inputs are not supported by test-model"
        ):
            _run_tokenize(tm, request)

        tm._validate_one_request.assert_not_called()

    def test_empty_audio_payload_is_not_rejected(self):
        """Empty audio payloads carry no audio; an is-not-None check would
        wrongly reject them (batch normalization fills audio_data with
        [None] * n for text-only batches)."""
        for payload in (None, [], [None], [[None]]):
            with self.subTest(payload=payload):
                tm = _make_tm()
                sentinel = object()
                _stub_tokenize_pipeline(tm, sentinel)

                self.assertIs(_run_tokenize(tm, _make_request(payload)), sentinel)

    def test_audio_rejected_when_processor_drops_it(self):
        """A vision processor may return text or image inputs after dropping audio."""
        for modalities in (None, (), (Modality.IMAGE,)):
            with self.subTest(modalities=modalities):
                tm = _make_tm(declares_audio=False)
                mm_output = (
                    None
                    if modalities is None
                    else MultimodalProcessorOutput(
                        mm_items=[
                            MultimodalDataItem(modality=modality)
                            for modality in modalities
                        ]
                    )
                )
                _stub_tokenize_pipeline(tm, object(), mm_output)
                request = GenerateReqInput(
                    input_ids=[1, 2, 3],
                    image_data=["x.png"] if modalities else None,
                    audio_data=["x.wav"],
                )

                with self.assertRaisesRegex(
                    ValueError, "Audio inputs are not supported by test-model"
                ):
                    _run_tokenize(tm, request)

    def test_dropped_audio_releases_image_leases(self):
        def proxy(offset):
            return Mock(
                spec=CudaIpcTensorTransportProxy,
                proxy_state={"ipc_extra": {"pool_handle": ("test-pool",)}},
                ready_byte_offset=offset,
                ack_byte_offset=offset + 4,
                generation=1,
            )

        for error in (None, RuntimeError("cancel failed")):
            with self.subTest(error=error):
                tm = _make_tm(declares_audio=False)
                pool = tm.mm_processor.cudaipc_mmfeature_pool = Mock()
                pool.cancel_proxy.side_effect = [error, None]
                first, second = proxy(0), proxy(12)
                output = MultimodalProcessorOutput(
                    mm_items=[
                        MultimodalDataItem(modality=Modality.IMAGE, feature=first),
                        MultimodalDataItem(
                            modality=Modality.IMAGE,
                            feature=first,
                            precomputed_embeddings=second,
                        ),
                    ]
                )
                _stub_tokenize_pipeline(tm, object(), output)
                request = GenerateReqInput(
                    input_ids=[1, 2, 3], image_data=["x.png"], audio_data=["x.wav"]
                )

                with self.assertRaisesRegex(
                    ValueError, "Audio inputs are not supported by test-model"
                ):
                    _run_tokenize(tm, request)

                self.assertEqual(
                    pool.cancel_proxy.call_args_list, [call(first), call(second)]
                )

    def test_image_with_empty_audio_slot_is_allowed(self):
        tm = _make_tm(declares_audio=False)
        sentinel = object()
        mm_output = MultimodalProcessorOutput(
            mm_items=[MultimodalDataItem(modality=Modality.IMAGE)]
        )
        _stub_tokenize_pipeline(tm, sentinel, mm_output)
        request = GenerateReqInput(
            input_ids=[1, 2, 3], image_data=["x.png"], audio_data=[None]
        )

        self.assertIs(_run_tokenize(tm, request), sentinel)

    def test_audio_allowed_when_processor_returns_audio(self):
        # Audio-capable models can use layouts without a top-level audio_config.
        tm = _make_tm(audio_config=_ABSENT)
        sentinel = object()
        mm_output = MultimodalProcessorOutput(
            mm_items=[MultimodalDataItem(modality=Modality.AUDIO)]
        )
        _stub_tokenize_pipeline(tm, sentinel, mm_output)

        self.assertIs(_run_tokenize(tm, _make_request(["x.wav"])), sentinel)

    def test_audio_request_without_a_processor_keeps_existing_behavior(self):
        tm = _make_tm(declares_audio=False)
        tm.mm_processor = None
        sentinel = object()
        _stub_tokenize_pipeline(tm, sentinel)

        self.assertIs(_run_tokenize(tm, _make_request(["x.wav"])), sentinel)

    def test_request_waiting_for_remote_encoder_is_allowed(self):
        tm = _make_tm(declares_audio=False)
        sentinel = object()
        _stub_tokenize_pipeline(tm, sentinel)
        request = _make_request(["x.wav"])
        request.need_wait_for_mm_inputs = True

        self.assertIs(_run_tokenize(tm, request, language_only=True), sentinel)

    def test_language_model_only_message_takes_precedence(self):
        tm = _make_tm()
        request = _make_request(["x.wav"])

        with self.assertRaisesRegex(ValueError, "--language-model-only"):
            _run_tokenize(tm, request, language_model_only=True)


if __name__ == "__main__":
    unittest.main(verbosity=2)
