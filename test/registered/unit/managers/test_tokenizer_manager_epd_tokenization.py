"""Unit tests for raw-prompt tokenization skipping under --language-only EPD."""

import asyncio
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, Mock, patch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt.disaggregation.encoder.receiver import (  # noqa: E402
    WaitingMMRequestBase,
    WaitingMMRequestStatus,
)
from sglang.srt.managers.io_struct import GenerateReqInput  # noqa: E402
from sglang.srt.managers.req_types import MultimodalProcessorOutput  # noqa: E402
from sglang.srt.managers.tokenizer_manager import TokenizerManager  # noqa: E402

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class _TokenizerManagerStub:
    _will_process_mm_in_tokenizer = staticmethod(
        TokenizerManager._will_process_mm_in_tokenizer
    )
    _tokenize_one_request = TokenizerManager._tokenize_one_request
    _validate_token_indices_to_pool = TokenizerManager._validate_token_indices_to_pool

    def __init__(self):
        self.model_config = MagicMock()
        self.model_config.hf_config = SimpleNamespace(
            architectures=["Glm5NextForConditionalGeneration"]
        )
        self.served_model_name = "test-glm5-next"
        self.tokenizer = object()
        self.mm_needs_remote_encoder = False
        self._mm_shm_sender_cache = None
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


class _WaitingRequestAssembleStub(WaitingMMRequestBase):
    def __init__(self, expanded_input_ids, token_indices_to_pool):
        self.rid = "req-1"
        self.status = WaitingMMRequestStatus.PENDING
        self.recv_req = SimpleNamespace(
            input_text="describe <image>",
            input_ids=[1, 2, 3, 4],
            token_indices_to_pool=token_indices_to_pool,
            mm_routing_labels={},
            mm_inputs=None,
        )
        self.mm_processor = SimpleNamespace(
            prefer_tokenized_input=False,
            get_validated_mm_data=Mock(
                return_value=MultimodalProcessorOutput(
                    mm_items=[], input_ids=list(expanded_input_ids)
                )
            ),
        )
        self.recv_embedding_data = SimpleNamespace(get_mm_extra_meta=lambda: {})
        self._pool_slot_id = None
        self.embedding_pool = None
        self._mm_finalizer = None

    def send_encode_request(self) -> None:
        pass

    def _prepare_embedding_buffer(self) -> bool:
        return True

    def _extract_embedding_from_buffer(self, *args, **kwargs):
        return None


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
    @patch("sglang.srt.managers.tokenizer_manager.get_disagg")
    def test_count_video_prompt_without_dispatch(self, disagg):
        tm = _TokenizerManagerStub()
        obj = GenerateReqInput(
            text="describe", video_data=["clip"], image_data=["image"]
        )
        disagg.return_value = SimpleNamespace(
            language_only=False, language_model_only=False
        )
        process = tm.mm_processor.process_mm_data_async
        process.return_value = SimpleNamespace(
            mm_items=[object()], input_ids=list(range(41))
        )
        for prefer_ids, prompt in ((False, "describe"), (True, [1, 2])):
            with self.subTest(prefer_ids=prefer_ids):
                tm.mm_processor.prefer_tokenized_input = prefer_ids
                tm.mm_processor.generates_input_ids_from_raw_prompt = False
                self.assertEqual(
                    asyncio.run(TokenizerManager.count_video_prompt_tokens(tm, obj)), 41
                )
                process.assert_awaited_with(
                    image_data=obj.image_data,
                    audio_data=None,
                    input_text=prompt,
                    request_obj=obj,
                )
        tm._validate_mm_limits.assert_called_with(obj)
        tm.mm_receiver.recv_mm_data.assert_not_awaited()
        tm._create_tokenized_object.assert_not_called()

    @patch("sglang.srt.managers.tokenizer_manager.get_disagg")
    def test_video_count_never_falls_back_to_placeholder_length(self, disagg):
        tm = _TokenizerManagerStub()
        obj = GenerateReqInput(input_ids=[1, 2], video_data=["clip"])
        disagg.return_value = SimpleNamespace(
            language_only=False, language_model_only=False
        )
        process = tm.mm_processor.process_mm_data_async
        for result in (
            None,
            SimpleNamespace(mm_items=[], input_ids=[1, 2]),
            SimpleNamespace(mm_items=[object()], input_ids=None),
            SimpleNamespace(mm_items=[object()], input_ids=[]),
        ):
            process.return_value = result
            with self.assertRaisesRegex(ValueError, "expand"):
                asyncio.run(TokenizerManager.count_video_prompt_tokens(tm, obj))
        process.reset_mock()
        tm._validate_mm_limits.side_effect = ValueError("Video count exceeds limit")
        with self.assertRaisesRegex(ValueError, "exceeds limit"):
            asyncio.run(TokenizerManager.count_video_prompt_tokens(tm, obj))
        disagg.return_value.language_only = True
        with self.assertRaisesRegex(ValueError, "local"):
            asyncio.run(TokenizerManager.count_video_prompt_tokens(tm, obj))
        disagg.return_value.language_only = False
        tm.mm_processor = None
        with self.assertRaisesRegex(ValueError, "local"):
            asyncio.run(TokenizerManager.count_video_prompt_tokens(tm, obj))
        process.assert_not_awaited()
        tm.mm_receiver.recv_mm_data.assert_not_awaited()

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

    def test_deferred_epd_defers_token_indices_to_pool_upper_bound(self):
        tm = _TokenizerManagerStub()
        req = GenerateReqInput(
            text="describe <image>",
            image_data=["http://example.com/img.png"],
            need_wait_for_mm_inputs=True,
            sampling_params={"max_new_tokens": 0},
            token_indices_to_pool=[10],
        )
        with patch(
            "sglang.srt.managers.tokenizer_manager.get_disagg",
            return_value=SimpleNamespace(
                language_model_only=False,
                language_only=True,
                encoder_transfer_backend="zmq_to_scheduler",
            ),
        ):
            # Unexpanded raw prompt (4 tokens) must not reject index 10 before expansion.
            tm._validate_token_indices_to_pool(req, [1, 2, 3, 4])

            # Invalid empty / negative indices are still rejected up front.
            for bad_indices in ([], [-1]):
                bad_req = GenerateReqInput(
                    text="describe <image>",
                    image_data=["http://example.com/img.png"],
                    need_wait_for_mm_inputs=True,
                    sampling_params={"max_new_tokens": 0},
                    token_indices_to_pool=bad_indices,
                )
                with self.assertRaisesRegex(ValueError, "token_indices_to_pool"):
                    tm._validate_token_indices_to_pool(bad_req, [1, 2, 3, 4])

        # Non-deferred requests still validate the upper bound immediately.
        with patch(
            "sglang.srt.managers.tokenizer_manager.get_disagg",
            return_value=SimpleNamespace(
                language_model_only=False,
                language_only=False,
                encoder_transfer_backend="zmq_to_scheduler",
            ),
        ):
            with self.assertRaisesRegex(ValueError, "token_indices_to_pool"):
                tm._validate_token_indices_to_pool(req, [1, 2, 3, 4])

    def test_finish_assemble_validates_token_indices_to_pool_against_expanded_ids(self):
        expanded = list(range(11))

        ok_req = _WaitingRequestAssembleStub(expanded, token_indices_to_pool=[10])
        ok_req._finish_assemble(recv_embedding={})
        self.assertEqual(ok_req.status, WaitingMMRequestStatus.SUCCESS)
        self.assertEqual(list(ok_req.recv_req.input_ids), expanded)

        bad_req = _WaitingRequestAssembleStub(expanded, token_indices_to_pool=[11])
        with self.assertRaisesRegex(ValueError, r"positions in \[0, 11\)"):
            bad_req._finish_assemble(recv_embedding={})
        self.assertEqual(bad_req.status, WaitingMMRequestStatus.PENDING)
        self.assertIsNone(bad_req.recv_req.mm_inputs)


if __name__ == "__main__":
    unittest.main()
