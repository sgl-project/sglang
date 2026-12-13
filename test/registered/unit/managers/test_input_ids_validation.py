"""Unit tests for input_ids vocabulary bounds validation in TokenizerManager."""

import asyncio
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt.configs.inkling2 import INKLING2_ARCHS  # noqa: E402
from sglang.srt.configs.model_config import ModelConfig  # noqa: E402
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
from sglang.srt.multimodal.processors.base_processor import (  # noqa: E402
    MultimodalSpecialTokens,
)
from sglang.srt.multimodal.processors.llava import LlavaImageProcessor  # noqa: E402
from sglang.srt.runtime_context import get_context  # noqa: E402

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


def _derive_model_config(**overrides) -> ModelConfig:
    defaults = dict(
        architectures=["Qwen3ForCausalLM"],
        model_type="qwen3",
        hidden_size=64,
        num_attention_heads=4,
        num_hidden_layers=2,
        vocab_size=32,
        num_key_value_heads=4,
    )
    defaults.update(overrides)
    cfg = SimpleNamespace(**defaults)
    model_config = ModelConfig.__new__(ModelConfig)
    model_config.hf_config = cfg
    model_config.hf_text_config = cfg
    model_config._derive_model_shapes()
    model_config.joint_head_config = None
    model_config.pointer_head = None
    return model_config


class TestInputIdsValidation(CustomTestCase):
    def setUp(self):
        override = get_context().override_server_args(mm_process_config={})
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
        self.manager.served_model_name = "test-model"
        self.manager.model_config = SimpleNamespace(
            joint_head_config=None,
            pointer_head=None,
            vocab_size=32,
            token_id_vocab_size=32,
            input_vocab_size=32,
            hf_config=SimpleNamespace(architectures=["Qwen3ForCausalLM"]),
        )

    @staticmethod
    def _patch_disagg(*, language_only: bool = False):
        return patch(
            "sglang.srt.managers.tokenizer_manager.get_disagg",
            return_value=SimpleNamespace(
                language_model_only=False,
                language_only=language_only,
                encoder_transfer_backend="zmq_to_scheduler",
            ),
        )

    def test_accepts_in_range_and_empty_input_ids(self):
        for ids in (None, [], [0], [0, 1, 31]):
            with self.subTest(input_ids=ids):
                req = GenerateReqInput(input_ids=ids, sampling_params={})
                self.manager._validate_one_request(req, req.input_ids)

    def test_rejects_out_of_vocab_generate_input_ids(self):
        """Client token IDs outside [0, input_vocab_size) must fail before scheduling."""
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

    def test_model_config_derives_input_vocab_size_for_special_architectures(self):
        """Input bounds must match embed_tokens rows on GLM-Image, Inkling2, and Mllama."""
        cases = (
            (
                "GlmImageForConditionalGeneration",
                dict(vocab_size=168064, vision_vocab_size=16512),
                168064,
                [16791, 31490, 167841],
                168064,
            ),
            (
                next(iter(INKLING2_ARCHS)),
                dict(vocab_size=32, padded_vocab_size=64),
                32,
                [0, 31],
                32,
            ),
            (
                "MllamaForConditionalGeneration",
                dict(vocab_size=128256),
                128264,
                [1, 128256],
                128264,
            ),
        )
        for arch, overrides, expected_bound, ok_ids, bad_id in cases:
            with self.subTest(arch=arch):
                self.manager.model_config = _derive_model_config(
                    architectures=[arch], **overrides
                )
                self.assertEqual(
                    self.manager.model_config.input_vocab_size, expected_bound
                )
                req_ok = GenerateReqInput(input_ids=ok_ids, sampling_params={})
                self.manager._validate_one_request(req_ok, req_ok.input_ids)

                req_bad = GenerateReqInput(input_ids=[1, bad_id], sampling_params={})
                with self.assertRaisesRegex(
                    ValueError,
                    f"input_ids contains out-of-vocabulary token id {bad_id}; "
                    rf"valid range is \[0, {expected_bound}\)\.",
                ):
                    self.manager._validate_one_request(req_bad, req_bad.input_ids)

    def test_rejects_out_of_vocab_before_auto_and_embedding_truncation(self):
        """OOV token IDs in the tail must not be hidden by truncation."""
        self.manager.allow_auto_truncate = True
        self.manager.max_req_input_len = 4
        self.manager._embedding_preserve_last_token_id = None
        req = GenerateReqInput(input_ids=[1, 2, 3, 4, 999], sampling_params={})
        with self.assertRaisesRegex(
            ValueError, "input_ids contains out-of-vocabulary token id 999"
        ):
            self.manager._validate_one_request(req, req.input_ids)

        self.manager.is_generation = False
        self.manager._create_tokenized_object = Mock()
        emb_req = EmbeddingReqInput(
            input_ids=[1, 2, 3, 4, 999],
            embedding_truncate="END",
            embedding_max_tokens=4,
        )

        async def run_emb():
            with self._patch_disagg():
                return await self.manager._tokenize_one_request(emb_req)

        with self.assertRaisesRegex(
            ValueError, "input_ids contains out-of-vocabulary token id 999"
        ):
            asyncio.run(run_emb())
        self.manager._create_tokenized_object.assert_not_called()

    def test_rejects_out_of_vocab_embedding_input_ids(self):
        self.manager.is_generation = False
        req = EmbeddingReqInput(input_ids=[1, 4294967295])
        with self.assertRaisesRegex(
            ValueError, "input_ids contains out-of-vocabulary token id 4294967295"
        ):
            self.manager._validate_one_request(req, req.input_ids)

    def test_permits_declared_mm_placeholder_ids_only_for_present_modalities(self):
        """Only placeholder IDs whose valid media modality was sent may bypass vocab bounds."""
        image_item = MultimodalDataItem(modality=Modality.IMAGE)
        mm_inputs = MultimodalProcessorOutput(
            mm_items=[image_item],
            im_token_id=-101,
            audio_token_id=-102,
        )
        self.manager.mm_processor = SimpleNamespace(
            mm_tokens=MultimodalSpecialTokens(
                image_token_id=-101,
                audio_token_id=-102,
            )
        )
        req_mm = GenerateReqInput(input_ids=[1, -101, 5], sampling_params={})
        self.manager._validate_one_request(
            req_mm, req_mm.input_ids, is_multimodal=True, mm_inputs=mm_inputs
        )

        # Audio media was not sent, so audio_token_id must be rejected.
        for bad_ids, offending in (
            ([1, -101, -102, 5], "-102"),
            ([1, -101, 4294967295], "4294967295"),
        ):
            with self.subTest(bad_ids=bad_ids):
                req_bad = GenerateReqInput(input_ids=bad_ids, sampling_params={})
                with self.assertRaisesRegex(
                    ValueError,
                    f"input_ids contains out-of-vocabulary token id {offending}",
                ):
                    self.manager._validate_one_request(
                        req_bad,
                        req_bad.input_ids,
                        is_multimodal=True,
                        mm_inputs=mm_inputs,
                    )

        # Empty or invalid mm_items must not whitelist OOV placeholder IDs.
        invalid_item = MultimodalDataItem(modality=None)
        for bad_mm in (
            MultimodalProcessorOutput(mm_items=[], im_token_id=-101),
            MultimodalProcessorOutput(mm_items=[invalid_item], im_token_id=-101),
        ):
            with self.subTest(mm_items=bad_mm.mm_items):
                with self.assertRaisesRegex(
                    ValueError, "input_ids contains out-of-vocabulary token id -101"
                ):
                    self.manager._validate_one_request(
                        req_mm, [1, -101, 5], is_multimodal=True, mm_inputs=bad_mm
                    )

        # Without media, the same placeholder ID is rejected.
        req_text = GenerateReqInput(input_ids=[1, -101, 5], sampling_params={})
        with self.assertRaisesRegex(
            ValueError, "input_ids contains out-of-vocabulary token id -101"
        ):
            self.manager._validate_one_request(
                req_text, req_text.input_ids, is_multimodal=False
            )

    def test_llava_image_processor_exposes_placeholder_token_id(self):
        """LlavaImageProcessor returns im_token_id=None and must allow its placeholder ID."""
        for arch, cfg_kwargs, placeholder_id, vocab_size in (
            ("LlavaMistralForCausalLM", {}, 32000, 32000),
            ("LlavaLlamaForCausalLM", {"image_token_index": -200}, -200, 32000),
        ):
            with self.subTest(arch=arch):
                hf_config = SimpleNamespace(architectures=[arch], **cfg_kwargs)
                self.manager.mm_processor = LlavaImageProcessor(
                    hf_config,
                    SimpleNamespace(base_gpu_id=0),
                    SimpleNamespace(),
                    "default",
                    skip_mm_pool=True,
                )
                self.manager.model_config.input_vocab_size = vocab_size
                mm_inputs = MultimodalProcessorOutput(
                    mm_items=[MultimodalDataItem(modality=Modality.IMAGE)]
                )
                req = GenerateReqInput(
                    input_ids=[1, placeholder_id, 5], sampling_params={}
                )
                self.manager._validate_one_request(
                    req, req.input_ids, is_multimodal=True, mm_inputs=mm_inputs
                )
                req_bad = GenerateReqInput(
                    input_ids=[1, placeholder_id, vocab_size + 1], sampling_params={}
                )
                with self.assertRaisesRegex(
                    ValueError,
                    f"input_ids contains out-of-vocabulary token id {vocab_size + 1}",
                ):
                    self.manager._validate_one_request(
                        req_bad,
                        req_bad.input_ids,
                        is_multimodal=True,
                        mm_inputs=mm_inputs,
                    )

    def test_remote_encoder_waiting_requires_language_only_and_matching_media(self):
        """Client-forged need_wait_for_mm_inputs must not bypass validation without remote media."""
        self.manager.mm_processor = SimpleNamespace(
            mm_tokens=MultimodalSpecialTokens(
                image_token_id=-101,
                audio_token_id=-102,
            ),
            prefer_tokenized_input=True,
        )
        sentinel = object()
        self.manager._create_tokenized_object = Mock(return_value=sentinel)
        self.manager._validate_mm_limits = Mock()
        self.manager._normalize_mm_content_hashes = Mock()

        async def tokenize(req, *, language_only: bool):
            with self._patch_disagg(language_only=language_only):
                return await self.manager._tokenize_one_request(req)

        # Forged flag on a non-disagg server or without media must be rejected.
        for language_only in (False, True):
            with self.subTest(forged_language_only=language_only):
                forged = GenerateReqInput(
                    input_ids=[1, -101, 2],
                    sampling_params={},
                    need_wait_for_mm_inputs=True,
                )
                with self.assertRaisesRegex(
                    ValueError, "input_ids contains out-of-vocabulary token id -101"
                ):
                    asyncio.run(tokenize(forged, language_only=language_only))

        # Legitimate EPD remote-encoder request allows only the sent modality's token.
        req_ok = GenerateReqInput(
            input_ids=[1, -101, 2],
            image_data=["dummy.png"],
            sampling_params={},
            need_wait_for_mm_inputs=True,
        )
        self.assertIs(asyncio.run(tokenize(req_ok, language_only=True)), sentinel)

        for bad_ids, offending in (([1, -102, 2], "-102"), ([1, -101, 999], "999")):
            with self.subTest(bad_ids=bad_ids):
                req_bad = GenerateReqInput(
                    input_ids=bad_ids,
                    image_data=["dummy.png"],
                    sampling_params={},
                    need_wait_for_mm_inputs=True,
                )
                with self.assertRaisesRegex(
                    ValueError,
                    f"input_ids contains out-of-vocabulary token id {offending}",
                ):
                    asyncio.run(tokenize(req_bad, language_only=True))

    def test_batch_tokenize_and_process_rejects_out_of_vocab_item(self):
        """Batch generate and batch embedding paths must preserve and validate each item."""
        cases = (
            (
                True,
                GenerateReqInput(
                    input_ids=[[1, 2], [1, 4294967295]], sampling_params={}
                ),
                r"input_ids contains out-of-vocabulary token id 4294967295; "
                r"valid range is \[0, 32\)\.",
            ),
            (
                False,
                EmbeddingReqInput(input_ids=[[1, 2], [1, 32]]),
                r"input_ids contains out-of-vocabulary token id 32; "
                r"valid range is \[0, 32\)\.",
            ),
        )
        for is_generation, req, error_regex in cases:
            with self.subTest(req_type=type(req).__name__):
                self.manager.is_generation = is_generation
                self.manager._create_tokenized_object = Mock(
                    side_effect=lambda obj, text, ids, embeds, mm, types: (
                        SimpleNamespace(input_ids=ids)
                    )
                )
                req.normalize_batch_and_arguments()

                async def run():
                    with self._patch_disagg():
                        return await self.manager._batch_tokenize_and_process(
                            req.batch_size, req
                        )

                with self.assertRaisesRegex(ValueError, error_regex):
                    asyncio.run(run())
                self.manager._create_tokenized_object.assert_called_once()
                self.assertEqual(
                    self.manager._create_tokenized_object.call_args.args[2], [1, 2]
                )

    def test_tokenize_one_request_rejects_bad_input_ids_before_creating_tokenized_obj(
        self,
    ):
        self.manager._create_tokenized_object = Mock()
        req = GenerateReqInput(input_ids=[1, 4294967295], sampling_params={})

        async def run():
            with self._patch_disagg():
                return await self.manager._tokenize_one_request(req)

        with self.assertRaisesRegex(
            ValueError, "input_ids contains out-of-vocabulary token id 4294967295"
        ):
            asyncio.run(run())

        self.manager._create_tokenized_object.assert_not_called()

    def test_rejects_malformed_input_ids_before_mm_processing(self):
        """Non-integer client input_ids must fail before downloading or decoding media."""
        process_mock = AsyncMock()
        self.manager.mm_processor = SimpleNamespace(
            mm_tokens=MultimodalSpecialTokens(image_token_id=-101),
            prefer_tokenized_input=True,
            process_mm_data_async=process_mock,
        )
        req = GenerateReqInput(
            input_ids=[1, "bad"],
            image_data=["dummy.png"],
            sampling_params={},
        )

        async def run():
            with self._patch_disagg():
                return await self.manager._tokenize_one_request(req)

        with self.assertRaisesRegex(
            ValueError, "input_ids must be a flat list of integers"
        ):
            asyncio.run(run())
        process_mock.assert_not_called()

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
            mm_tokens=MultimodalSpecialTokens(image_token_id=-101),
            prefer_tokenized_input=True,
            process_mm_data_async=AsyncMock(return_value=mm_inputs),
            finalize_cache_identities=Mock(),
        )
        sentinel = object()
        self.manager._create_tokenized_object = Mock(return_value=sentinel)
        self.manager._validate_mm_limits = Mock()
        self.manager._normalize_mm_content_hashes = Mock()
        req = GenerateReqInput(
            input_ids=[1, -101, 2],
            image_data=["dummy.png"],
            sampling_params={},
        )

        async def run():
            with self._patch_disagg():
                return await self.manager._tokenize_one_request(req)

        result = asyncio.run(run())
        self.assertIs(result, sentinel)
        self.manager._create_tokenized_object.assert_called_once()


if __name__ == "__main__":
    unittest.main()
