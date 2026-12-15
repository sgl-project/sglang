"""Unit tests for raw-prompt tokenization skipping under --language-only EPD."""

import asyncio
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, Mock, patch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt.managers.io_struct import GenerateReqInput  # noqa: E402
from sglang.srt.managers.req_types import MultimodalProcessorOutput  # noqa: E402
from sglang.srt.managers.tokenizer_manager import TokenizerManager  # noqa: E402

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class _TokenizerManagerStub:
    _will_process_mm_in_tokenizer = staticmethod(
        TokenizerManager._will_process_mm_in_tokenizer
    )
    _tokenize_one_request = TokenizerManager._tokenize_one_request

    def __init__(self):
        self.model_config = MagicMock()
        self.model_config.hf_config = SimpleNamespace(
            architectures=["Glm5NextForConditionalGeneration"]
        )
        self.served_model_name = "test-glm5-next"
        self.tokenizer = object()
        self.mm_needs_remote_encoder = False
        self.mm_processor = SimpleNamespace(
            generates_input_ids_from_raw_prompt=True,
            prefer_tokenized_input=False,
            mm_tokens=SimpleNamespace(audio_token=None),
            process_mm_data_async=AsyncMock(
                return_value=MultimodalProcessorOutput(
                    mm_items=[], input_ids=[10, 20, 30]
                )
            ),
            finalize_cache_identities=Mock(),
        )
        self.mm_receiver = SimpleNamespace(
            recv_mm_data=AsyncMock(
                return_value=MultimodalProcessorOutput(mm_items=[], input_ids=[40, 50])
            )
        )
        self._tokenize_texts = AsyncMock(return_value=([1, 2], None, None))
        self._validate_mm_limits = Mock()
        self._normalize_mm_content_hashes = Mock()
        self._truncate_embedding_input = Mock(
            side_effect=lambda obj, input_ids, token_type_ids, mm_inputs, special_tokens_mask: (
                input_ids,
                token_type_ids,
                mm_inputs,
            )
        )
        self._validate_one_request = Mock()
        self._create_tokenized_object = Mock(
            side_effect=lambda obj, input_text, input_ids, input_embeds, mm_inputs, token_type_ids: (
                SimpleNamespace(input_ids=input_ids, mm_inputs=mm_inputs)
            )
        )


def _run_tokenize(
    tm: _TokenizerManagerStub,
    *,
    language_only: bool,
    encoder_transfer_backend: str,
    need_wait_for_mm_inputs: bool,
):
    request = GenerateReqInput(
        text="describe <|image|>",
        image_data=["http://example.com/img.png"],
        need_wait_for_mm_inputs=need_wait_for_mm_inputs,
    )

    async def drive():
        with patch(
            "sglang.srt.managers.tokenizer_manager.get_disagg",
            return_value=SimpleNamespace(
                language_model_only=False,
                language_only=language_only,
                encoder_transfer_backend=encoder_transfer_backend,
            ),
        ):
            return await tm._tokenize_one_request(request)

    return asyncio.run(drive())


class TestTokenizerManagerEpdTokenization(CustomTestCase):
    def test_non_epd_skips_redundant_raw_prompt_tokenization(self):
        tm = _TokenizerManagerStub()
        out = _run_tokenize(
            tm,
            language_only=False,
            encoder_transfer_backend="zmq_to_scheduler",
            need_wait_for_mm_inputs=False,
        )
        tm._tokenize_texts.assert_not_awaited()
        tm.mm_processor.process_mm_data_async.assert_awaited_once()
        self.assertEqual(out.input_ids, [10, 20, 30])

    def test_language_only_deferred_epd_keeps_initial_tokenization(self):
        for backend in ("zmq_to_scheduler", "mooncake"):
            with self.subTest(backend=backend):
                tm = _TokenizerManagerStub()
                out = _run_tokenize(
                    tm,
                    language_only=True,
                    encoder_transfer_backend=backend,
                    need_wait_for_mm_inputs=True,
                )
                tm._tokenize_texts.assert_awaited_once()
                tm.mm_processor.process_mm_data_async.assert_not_awaited()
                self.assertEqual(out.input_ids, [1, 2])
                self.assertIsNone(out.mm_inputs)

    def test_language_only_local_fallback_skips_redundant_tokenization(self):
        for backend in ("zmq_to_scheduler", "mooncake"):
            with self.subTest(backend=backend):
                tm = _TokenizerManagerStub()
                out = _run_tokenize(
                    tm,
                    language_only=True,
                    encoder_transfer_backend=backend,
                    need_wait_for_mm_inputs=False,
                )
                tm._tokenize_texts.assert_not_awaited()
                tm.mm_processor.process_mm_data_async.assert_awaited_once()
                self.assertEqual(out.input_ids, [10, 20, 30])

    def test_language_only_zmq_to_tokenizer_skips_redundant_tokenization(self):
        tm = _TokenizerManagerStub()
        out = _run_tokenize(
            tm,
            language_only=True,
            encoder_transfer_backend="zmq_to_tokenizer",
            need_wait_for_mm_inputs=True,
        )
        tm._tokenize_texts.assert_not_awaited()
        tm.mm_receiver.recv_mm_data.assert_awaited_once()
        tm.mm_processor.process_mm_data_async.assert_not_awaited()
        self.assertEqual(out.input_ids, [40, 50])


if __name__ == "__main__":
    unittest.main()
