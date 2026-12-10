"""Unit tests for input_ids vocabulary bounds validation in TokenizerManager."""

import asyncio
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt.managers.io_struct import (  # noqa: E402
    EmbeddingReqInput,
    GenerateReqInput,
)
from sglang.srt.managers.req_types import (  # noqa: E402
    MultimodalDataItem,
    MultimodalProcessorOutput,
)
from sglang.srt.managers.tokenizer_manager import TokenizerManager  # noqa: E402
from sglang.srt.multimodal.modality import Modality  # noqa: E402
from sglang.srt.runtime_context import get_context  # noqa: E402

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


class TestInputIdsValidation(CustomTestCase):
    def setUp(self):
        override = get_context().override_server_args()
        override.install()
        self.addCleanup(override.restore)
        self.manager = TokenizerManager.__new__(TokenizerManager)
        self.manager.is_single_token_read = False
        self.manager.max_req_len = 128
        self.manager.max_req_input_len = 122
        self.manager.num_reserved_tokens = 0
        self.manager.allow_auto_truncate = False
        self.manager.validate_total_tokens = False
        self.manager.is_generation = True
        self.manager.mm_processor = None
        self.manager.model_config = SimpleNamespace(
            joint_head_config=None,
            pointer_head=None,
            vocab_size=32,
            token_id_vocab_size=32,
            hf_config=SimpleNamespace(architectures=["Qwen3ForCausalLM"]),
        )

    def test_accepts_in_range_and_empty_input_ids(self):
        for ids in (None, [], [0], [0, 1, 31]):
            with self.subTest(input_ids=ids):
                req = GenerateReqInput(input_ids=ids, sampling_params={})
                self.manager._validate_one_request(req, req.input_ids)

    def test_rejects_out_of_vocab_generate_input_ids(self):
        for bad_ids, offending in (
            ([1, 4294967295], "4294967295"),
            ([0, 32], "32"),
            ([-1, 2], "-1"),
            ([1, -101], "-101"),
        ):
            with self.subTest(input_ids=bad_ids):
                req = GenerateReqInput(input_ids=bad_ids, sampling_params={})
                with self.assertRaisesRegex(
                    ValueError,
                    f"input_ids contains out-of-vocabulary token id {offending}; "
                    r"valid range is \[0, 32\)\.",
                ):
                    self.manager._validate_one_request(req, req.input_ids)

    def test_uses_token_id_vocab_size_when_smaller_than_padded_vocab_size(self):
        self.manager.model_config.hf_text_config = SimpleNamespace(vocab_size=32)
        self.manager.model_config.vocab_size = 64
        self.manager.model_config.token_id_vocab_size = 32

        req_ok = GenerateReqInput(input_ids=[0, 31], sampling_params={})
        self.manager._validate_one_request(req_ok, req_ok.input_ids)

        req_bad = GenerateReqInput(input_ids=[0, 32], sampling_params={})
        with self.assertRaisesRegex(
            ValueError,
            r"input_ids contains out-of-vocabulary token id 32; valid range is \[0, 32\)\.",
        ):
            self.manager._validate_one_request(req_bad, req_bad.input_ids)

    def test_uses_hf_text_config_vocab_size_when_output_head_is_smaller(self):
        # GlmImageForConditionalGeneration overrides vocab_size and
        # token_id_vocab_size to vision_vocab_size (16512) for the output head
        # while embed_tokens uses hf_text_config.vocab_size (168064).
        self.manager.model_config.hf_text_config = SimpleNamespace(
            vocab_size=168064, vision_vocab_size=16512
        )
        self.manager.model_config.vocab_size = 16512
        self.manager.model_config.token_id_vocab_size = 16512

        req_ok = GenerateReqInput(input_ids=[16791, 31490, 167841], sampling_params={})
        self.manager._validate_one_request(req_ok, req_ok.input_ids)

        for bad_id in (168064, 4294967295):
            with self.subTest(bad_id=bad_id):
                req_bad = GenerateReqInput(input_ids=[1, bad_id], sampling_params={})
                with self.assertRaisesRegex(
                    ValueError,
                    f"input_ids contains out-of-vocabulary token id {bad_id}; "
                    r"valid range is \[0, 168064\)\.",
                ):
                    self.manager._validate_one_request(req_bad, req_bad.input_ids)

    def test_rejects_out_of_vocab_even_with_auto_truncate(self):
        self.manager.allow_auto_truncate = True
        self.manager.max_req_input_len = 4
        self.manager._embedding_preserve_last_token_id = None
        req = GenerateReqInput(input_ids=[1, 2, 3, 4, 999], sampling_params={})
        with self.assertRaisesRegex(
            ValueError, "input_ids contains out-of-vocabulary token id 999"
        ):
            self.manager._validate_one_request(req, req.input_ids)

    def test_rejects_out_of_vocab_embedding_input_ids(self):
        self.manager.is_generation = False
        req = EmbeddingReqInput(input_ids=[1, 4294967295])
        with self.assertRaisesRegex(
            ValueError, "input_ids contains out-of-vocabulary token id 4294967295"
        ):
            self.manager._validate_one_request(req, req.input_ids)

    def test_permits_declared_mm_placeholder_ids_only_when_media_present(self):
        image_item = MultimodalDataItem(modality=Modality.IMAGE)
        mm_inputs = MultimodalProcessorOutput(
            mm_items=[image_item],
            im_token_id=-101,
            audio_token_id=-102,
        )
        req_mm = GenerateReqInput(input_ids=[1, -101, -102, 5], sampling_params={})
        self.manager._validate_one_request(
            req_mm, req_mm.input_ids, is_multimodal=True, mm_inputs=mm_inputs
        )

        # Unrelated OOV ID must still be rejected on a multimodal request.
        req_mm_bad = GenerateReqInput(
            input_ids=[1, -101, 4294967295], sampling_params={}
        )
        with self.assertRaisesRegex(
            ValueError, "input_ids contains out-of-vocabulary token id 4294967295"
        ):
            self.manager._validate_one_request(
                req_mm_bad,
                req_mm_bad.input_ids,
                is_multimodal=True,
                mm_inputs=mm_inputs,
            )

        # Empty mm_items (e.g. text-only request through an MM processor) must
        # not whitelist out-of-vocabulary placeholder IDs.
        empty_mm = MultimodalProcessorOutput(mm_items=[], im_token_id=-101)
        with self.assertRaisesRegex(
            ValueError, "input_ids contains out-of-vocabulary token id -101"
        ):
            self.manager._validate_one_request(
                req_mm, [1, -101, 5], is_multimodal=True, mm_inputs=empty_mm
            )

        # Processors that omit im_token_id on MultimodalProcessorOutput (e.g.
        # precomputed embeddings in LLaVA) still declare it on mm_processor.mm_tokens.
        self.manager.mm_processor = SimpleNamespace(
            mm_tokens=SimpleNamespace(
                image_token_id=-200,
                video_token_id=None,
                audio_token_id=None,
            )
        )
        llava_mm = MultimodalProcessorOutput(mm_items=[image_item])
        self.manager._validate_one_request(
            req_mm, [1, -200, 5], is_multimodal=True, mm_inputs=llava_mm
        )
        self.manager.mm_processor = None

        # Without media, the same placeholder ID is rejected.
        req_text = GenerateReqInput(input_ids=[1, -101, 5], sampling_params={})
        with self.assertRaisesRegex(
            ValueError, "input_ids contains out-of-vocabulary token id -101"
        ):
            self.manager._validate_one_request(
                req_text, req_text.input_ids, is_multimodal=False
            )

    def test_rejects_out_of_vocab_item_in_batch_request(self):
        req = GenerateReqInput(input_ids=[[1, 2], [1, 4294967295]], sampling_params={})
        req.normalize_batch_and_arguments()
        self.manager._validate_one_request(req[0], req[0].input_ids)
        with self.assertRaisesRegex(
            ValueError, "input_ids contains out-of-vocabulary token id 4294967295"
        ):
            self.manager._validate_one_request(req[1], req[1].input_ids)

    def test_remote_encoder_waiting_permits_processor_mm_tokens(self):
        self.manager.mm_processor = SimpleNamespace(
            mm_tokens=SimpleNamespace(
                image_token_id=-101,
                video_token_id=None,
                audio_token_id=-102,
            )
        )
        req = GenerateReqInput(
            input_ids=[1, -101, 2],
            sampling_params={},
            need_wait_for_mm_inputs=True,
        )
        self.manager._validate_one_request(
            req, req.input_ids, is_multimodal=True, mm_inputs=None
        )

        req_bad = GenerateReqInput(
            input_ids=[1, -101, 4294967295],
            sampling_params={},
            need_wait_for_mm_inputs=True,
        )
        with self.assertRaisesRegex(
            ValueError, "input_ids contains out-of-vocabulary token id 4294967295"
        ):
            self.manager._validate_one_request(
                req_bad, req_bad.input_ids, is_multimodal=True, mm_inputs=None
            )

    def test_tokenize_one_request_rejects_bad_input_ids_before_creating_tokenized_obj(
        self,
    ):
        self.manager._create_tokenized_object = Mock()
        self.manager.served_model_name = "test-model"
        req = GenerateReqInput(input_ids=[1, 4294967295], sampling_params={})

        async def run():
            with patch(
                "sglang.srt.managers.tokenizer_manager.get_disagg",
                return_value=SimpleNamespace(
                    language_model_only=False,
                    language_only=False,
                    encoder_transfer_backend="zmq_to_scheduler",
                ),
            ):
                return await self.manager._tokenize_one_request(req)

        with self.assertRaisesRegex(
            ValueError, "input_ids contains out-of-vocabulary token id 4294967295"
        ):
            asyncio.run(run())

        self.manager._create_tokenized_object.assert_not_called()

    def test_rejects_non_int_and_bool_elements(self):
        for bad_ids in ([1, True], [False, 2], [1, "bad"], [1, 1.5]):
            with self.subTest(input_ids=bad_ids):
                req = GenerateReqInput(input_ids=bad_ids, sampling_params={})
                with self.assertRaisesRegex(
                    ValueError, "input_ids must be a flat list of integers"
                ):
                    self.manager._validate_one_request(req, req.input_ids)

    def test_tokenize_one_request_passes_mm_inputs_to_validation(self):
        mm_inputs = MultimodalProcessorOutput(
            mm_items=[MultimodalDataItem(modality=Modality.IMAGE)],
            input_ids=[1, -101, 2],
            im_token_id=-101,
        )
        self.manager.mm_processor = SimpleNamespace(
            mm_tokens=SimpleNamespace(audio_token=None),
            prefer_tokenized_input=True,
            process_mm_data_async=AsyncMock(return_value=mm_inputs),
            finalize_cache_identities=Mock(),
        )
        sentinel = object()
        self.manager._create_tokenized_object = Mock(return_value=sentinel)
        self.manager._validate_mm_limits = Mock()
        self.manager._normalize_mm_content_hashes = Mock()
        self.manager.served_model_name = "test-model"
        req = GenerateReqInput(
            input_ids=[1, -101, 2],
            image_data=["dummy.png"],
            sampling_params={},
        )

        async def run():
            with patch(
                "sglang.srt.managers.tokenizer_manager.get_disagg",
                return_value=SimpleNamespace(
                    language_model_only=False,
                    language_only=False,
                    encoder_transfer_backend="zmq_to_scheduler",
                ),
            ):
                return await self.manager._tokenize_one_request(req)

        result = asyncio.run(run())
        self.assertIs(result, sentinel)
        self.manager._create_tokenized_object.assert_called_once()


if __name__ == "__main__":
    unittest.main()
