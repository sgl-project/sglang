"""Tests for the common EPD precomputed-embedding boundary."""

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=1, suite="base-a-test-cpu")

import unittest
from unittest.mock import Mock

import torch

from sglang.srt.managers.req_types import MultimodalDataItem, MultimodalProcessorOutput
from sglang.srt.multimodal.modality import Modality
from sglang.srt.multimodal.processors.base_processor import (
    BaseMultimodalProcessor,
    BaseMultiModalProcessorOutput,
)
from sglang.srt.multimodal.transport.feature_transport import (
    MultimodalFeatureTransport,
)


class _StubProcessor(BaseMultimodalProcessor):
    async def process_mm_data_async(self, *args, **kwargs):
        raise NotImplementedError

    def get_mm_data(self, prompt, embeddings, **kwargs):
        return self.output


def _item(modality, rows, offsets):
    return MultimodalDataItem(
        modality=modality,
        offsets=offsets,
        precomputed_embeddings=torch.zeros(rows, 4),
    )


class TestPrecomputedEmbeddingValidation(unittest.TestCase):
    def setUp(self):
        self.processor = object.__new__(_StubProcessor)
        self.processor.processor_fingerprint = "sha256:" + "12" * 32

    def _validate(self, items, embeddings):
        self.processor.output = MultimodalProcessorOutput(
            input_ids=[1, 2, 3],
            mm_items=items,
        )
        return self.processor.get_validated_mm_data([], embeddings)

    def test_precomputed_input_preserves_caller_hash_and_offsets(self):
        payload = {
            "format": "precomputed_embedding",
            "feature": torch.zeros(2, 4),
            "offsets": [(1, 2)],
            "hash": 123,
        }
        self.processor._feature_transport = MultimodalFeatureTransport(
            "cpu", base_gpu_id=0, skip_mm_pool=True
        )
        self.processor._resolve_processor = Mock(return_value=(None, None))
        items, _, _ = self.processor.process_and_combine_mm_data(
            BaseMultiModalProcessorOutput(
                input_text="", input_ids=[7, 99, 99, 8], images=[payload]
            ),
            None,
        )
        self.assertEqual(items[0].hash, payload["hash"])
        self.assertEqual(items[0].offsets, payload["offsets"])

    def test_caller_identity_cannot_override_precomputed_tensor(self):
        self.processor._feature_transport = MultimodalFeatureTransport(
            "cpu", base_gpu_id=0, skip_mm_pool=True
        )
        self.processor._resolve_processor = Mock(return_value=(None, None))
        keys = []
        for feature in (
            torch.zeros(2, 4),
            torch.ones(2, 4),
            torch.zeros(2, 4, dtype=torch.bfloat16),
        ):
            payload = {
                "format": "precomputed_embedding",
                "feature": feature,
                "offsets": [(1, 2)],
                "hash": 7,
                "identity": b"x" * 32,
                "processor_fingerprint": "sha256:" + "00" * 32,
            }
            items, _, _ = self.processor.process_and_combine_mm_data(
                BaseMultiModalProcessorOutput(
                    input_text="", input_ids=[7, 99, 99, 8], images=[payload]
                ),
                None,
            )
            keys.append(items[0].cache_key)
        self.assertTrue(all(len(key) == 32 for key in keys))
        self.assertEqual(len(set(keys)), 3)
        self.assertNotIn(b"x" * 32, keys)

    def test_rejects_item_shorter_than_prompt_offsets(self):
        with self.assertRaisesRegex(RuntimeError, "expected 3 rows.*got 2"):
            self._validate(
                [_item(Modality.IMAGE, 2, [(1, 3)])],
                {Modality.IMAGE: torch.zeros(2, 4)},
            )

    def test_rejects_unconsumed_trailing_rows(self):
        with self.assertRaisesRegex(RuntimeError, "received 3 rows, consumed 2"):
            self._validate(
                [_item(Modality.IMAGE, 2, [(1, 2)])],
                {Modality.IMAGE: torch.zeros(3, 4)},
            )

    def test_rejects_missing_modality(self):
        with self.assertRaisesRegex(RuntimeError, "received 2 rows, consumed 0"):
            self._validate([], {Modality.VIDEO: torch.zeros(2, 4)})


    def test_unopted_and_subclass_processors_preserve_rank3_precomputed_embeddings(self):
        """Processors that do not declare normalize_precomputed_embeddings on their
        concrete class (including subclasses of QwenVLImageProcessor) preserve rank-3
        [N, T, H] precomputed tensors untouched in item.feature."""
        from types import SimpleNamespace
        from transformers import (
            PreTrainedTokenizerFast,
            Qwen2VLConfig,
            Qwen2VLImageProcessor,
            Qwen2VLProcessor,
            Qwen2VLVideoProcessor,
        )
        from tokenizers import Tokenizer, models
        from sglang.srt.multimodal.processors.qwen_vl import QwenVLImageProcessor
        from sglang.srt.runtime_context import publish, reset_context
        from sglang.srt.server_args import ServerArgs

        class _UnoptedQwenSubclass(QwenVLImageProcessor):
            pass

        vocab = {
            "<unk>": 0,
            "<|vision_start|>": 10,
            "<|image_pad|>": 11,
            "<|vision_end|>": 12,
            "<|video_pad|>": 13,
            "hi": 14,
        }
        tok = PreTrainedTokenizerFast(
            tokenizer_object=Tokenizer(models.WordLevel(vocab=vocab, unk_token="<unk>")),
            unk_token="<unk>",
            additional_special_tokens=[
                "<|vision_start|>",
                "<|image_pad|>",
                "<|vision_end|>",
                "<|video_pad|>",
            ],
        )
        hf_proc = Qwen2VLProcessor(
            image_processor=Qwen2VLImageProcessor(),
            tokenizer=tok,
            video_processor=Qwen2VLVideoProcessor(),
        )
        hf_cfg = Qwen2VLConfig(
            hidden_size=16,
            num_hidden_layers=1,
            num_attention_heads=2,
            num_key_value_heads=2,
            intermediate_size=32,
            vocab_size=64,
            image_token_id=11,
            video_token_id=13,
            vision_start_token_id=10,
            vision_end_token_id=12,
            vision_config={"patch_size": 14, "spatial_merge_size": 2, "hidden_size": 16, "depth": 1, "num_heads": 2},
        )
        server_args = ServerArgs(
            model_path="dummy", language_only=False, mm_process_config={}
        )
        reset_context()
        self.addCleanup(reset_context)
        publish(server_args, role="test")
        sub_proc = _UnoptedQwenSubclass(hf_cfg, server_args, hf_proc, None)
        self.addCleanup(sub_proc.shutdown)

        rank3 = torch.ones((1, 2, 16))
        payload = {
            "format": "precomputed_embedding",
            "feature": rank3,
            "offsets": [(2, 3)],
        }
        items, _, _ = sub_proc.process_and_combine_mm_data(
            BaseMultiModalProcessorOutput(
                input_text="", input_ids=[14, 10, 11, 11, 12], images=[payload]
            ),
            sub_proc.mm_tokens,
        )
        self.assertIsNone(items[0].precomputed_embeddings)
        self.assertEqual(tuple(items[0].feature.shape), (1, 2, 16))

    def test_kimi_vl_precomputed_embedding_and_language_only_fallback(self):
        """KimiVLImageProcessor normalizes valid projected embeddings on non-adaptive
        --language-only workers, rejects wrong widths, and remains flagged for
        remote-encoder enforcement on raw media."""
        import asyncio
        from types import SimpleNamespace
        from tokenizers import Tokenizer, models
        from transformers import PreTrainedTokenizerFast
        from sglang.srt.managers.mm_schedule import _get_precomputed_embedding
        from sglang.srt.model_loader.utils import model_skips_vision_tower_in_language_only
        from sglang.srt.multimodal.modality import MultimodalInputFormat
        from sglang.srt.multimodal.processors.kimi_vl import KimiVLImageProcessor
        from sglang.srt.runtime_context import publish, reset_context
        from sglang.srt.server_args import ServerArgs

        vocab = {"<unk>": 0, "<|media_pad|>": 10, "hi": 11}
        tok = PreTrainedTokenizerFast(
            tokenizer_object=Tokenizer(models.WordLevel(vocab=vocab, unk_token="<unk>")),
            unk_token="<unk>",
            additional_special_tokens=["<|media_pad|>"],
        )
        hf_proc = SimpleNamespace(tokenizer=tok, image_processor=SimpleNamespace())
        hf_cfg = SimpleNamespace(
            model_type="kimi_vl",
            architectures=["KimiVLForConditionalGeneration"],
            media_placeholder_token_id=10,
            text_config=SimpleNamespace(hidden_size=16),
            vision_config=SimpleNamespace(hidden_size=32),
            to_dict=lambda: {"model_type": "kimi_vl", "architectures": ["KimiVLForConditionalGeneration"]},
        )
        server_args = ServerArgs(
            model_path="dummy", language_only=True, mm_process_config={}
        )
        reset_context()
        self.addCleanup(reset_context)
        publish(server_args, role="test")
        proc = KimiVLImageProcessor(hf_cfg, server_args, hf_proc, None)
        self.addCleanup(proc.shutdown)

        self.assertTrue(
            model_skips_vision_tower_in_language_only(
                SimpleNamespace(hf_config=hf_cfg)
            )
        )

        supplied = torch.arange(32, dtype=torch.float32).reshape(2, 16)
        out = asyncio.run(
            proc.process_mm_data_async(
                image_data=[
                    {
                        "format": "precomputed_embedding",
                        "feature": supplied,
                    }
                ],
                input_text=[11, 10, 10],
                request_obj=SimpleNamespace(video_data=None, audio_data=None),
            )
        )
        item = out.mm_items[0]
        self.assertEqual(item.format, MultimodalInputFormat.PRECOMPUTED_EMBEDDING)
        self.assertIsNone(item.feature)
        self.assertIsNotNone(item.precomputed_embeddings)
        selected = _get_precomputed_embedding(
            items=[item],
            items_size=[0, 1],
            items_offset_list=[0, 1],
            prefix_length=[0],
            extend_length=[len(out.input_ids)],
        )
        self.assertIsNotNone(selected)
        torch.testing.assert_close(selected, supplied, atol=0.0, rtol=0.0)

        with self.assertRaisesRegex(ValueError, "hidden size 8, expected 16"):
            asyncio.run(
                proc.process_mm_data_async(
                    image_data=[
                        {
                            "format": "precomputed_embedding",
                            "feature": torch.ones((2, 8), dtype=torch.float32),
                        }
                    ],
                    input_text=[11, 10, 10],
                    request_obj=SimpleNamespace(video_data=None, audio_data=None),
                )
            )

    def test_batched_precomputed_requests_bypass_encoder_dispatch_and_validate_per_subrequest(self):
        """Normalized batched precomputed GenerateReqInput requests must bypass EPD
        dispatch without TypeError, and mixed-media checks must apply per subrequest."""
        from types import SimpleNamespace
        from sglang.srt.managers.io_struct import GenerateReqInput
        from sglang.srt.managers import tokenizer_manager as tm_mod
        from sglang.srt.runtime_context import publish, reset_context
        from sglang.srt.server_args import ServerArgs

        for backend in ("zmq_to_scheduler", "mooncake"):
            with self.subTest(backend=backend):
                reset_context()
                self.addCleanup(reset_context)
                publish(
                    ServerArgs(
                        model_path="dummy",
                        language_only=True,
                        enable_adaptive_dispatch_to_encoder=False,
                        encoder_urls=["http://127.0.0.1:30001"],
                        encoder_transfer_backend=backend,
                    ),
                    role="test",
                )
                send_mock = Mock(return_value=object())
                tm = SimpleNamespace(
                    mm_processor=SimpleNamespace(),
                    mm_receiver=SimpleNamespace(send_encode_request=send_mock),
                    _skip_decode_mm_receiver=False,
                    enable_trace=False,
                    rid_to_state={},
                    encoder_dispatch_ready={},
                )
                handle = tm_mod.TokenizerManager._handle_epd_disaggregation_encode_request

                # 1) All-precomputed batch bypasses EPD dispatch completely (no TypeError on list rid).
                batch_precomp = GenerateReqInput(
                    text=["a", "b"],
                    image_data=[
                        [{"format": "precomputed_embedding", "feature": torch.ones((2, 16))}],
                        [{"format": "precomputed_embedding", "feature": torch.ones((2, 16))}],
                    ],
                )
                batch_precomp.normalize_batch_and_arguments()
                self.assertTrue(tm_mod._request_has_only_precomputed_embeddings(batch_precomp))
                self.assertFalse(tm_mod._tm_epd_dispatch_enabled(tm, batch_precomp))
                handle(tm, batch_precomp)
                self.assertFalse(batch_precomp.need_wait_for_mm_inputs)
                send_mock.assert_not_called()

                # 2) Separate precomputed image (subreq 0) and precomputed video (subreq 1)
                #    are all-precomputed across subrequests and never trigger mixed-media error.
                batch_sep_modalities = GenerateReqInput(
                    text=["a", "b"],
                    image_data=[
                        [{"format": "precomputed_embedding", "feature": torch.ones((2, 16))}],
                        None,
                    ],
                    video_data=[
                        None,
                        {"format": "precomputed_embedding", "feature": torch.ones((2, 16))},
                    ],
                )
                batch_sep_modalities.normalize_batch_and_arguments()
                self.assertTrue(tm_mod._request_has_only_precomputed_embeddings(batch_sep_modalities))
                tm_mod._reject_mixed_precomputed_and_raw_epd_media(batch_sep_modalities)
                handle(tm, batch_sep_modalities)
                send_mock.assert_not_called()

                # 3) Subreq 0 precomputed image + Subreq 1 raw image: NOT mixed within a subrequest,
                #    and unsupported batch_size > 1 skips encoder dispatch cleanly (no list rid crash).
                #    Per-subrequest tokenization then exempts subreq 0 and rejects subreq 1 with 503.
                import fastapi

                batch_hetero_subreqs = GenerateReqInput(
                    text=["a", "b"],
                    image_data=[
                        [{"format": "precomputed_embedding", "feature": torch.ones((2, 16))}],
                        [b"raw-img"],
                    ],
                )
                batch_hetero_subreqs.normalize_batch_and_arguments()
                self.assertFalse(tm_mod._request_has_only_precomputed_embeddings(batch_hetero_subreqs))
                tm_mod._reject_mixed_precomputed_and_raw_epd_media(batch_hetero_subreqs)
                handle(tm, batch_hetero_subreqs)
                self.assertFalse(batch_hetero_subreqs.need_wait_for_mm_inputs)
                send_mock.assert_not_called()
                self.assertFalse(tm_mod._tm_epd_dispatch_enabled(tm, batch_hetero_subreqs[0]))
                self.assertTrue(tm_mod._tm_epd_dispatch_enabled(tm, batch_hetero_subreqs[1]))
                with self.assertRaises(fastapi.HTTPException) as exc_ctx:
                    tm_mod._reject_local_mm_without_encoder(mm_needs_remote_encoder=True)
                self.assertEqual(exc_ctx.exception.status_code, 503)
                self.assertIn("no encoder dispatch was available", exc_ctx.exception.detail)

                # 4) Mixing precomputed + raw within ONE subrequest still raises ValueError.
                batch_mixed_subreq = GenerateReqInput(
                    text=["a", "b"],
                    image_data=[
                        [
                            {"format": "precomputed_embedding", "feature": torch.ones((2, 16))},
                            b"raw-img",
                        ],
                        [b"raw-img-2"],
                    ],
                )
                batch_mixed_subreq.normalize_batch_and_arguments()
                with self.assertRaisesRegex(ValueError, "Cannot mix precomputed"):
                    handle(tm, batch_mixed_subreq)

    def test_qwen3_vl_deepstack_precomputed_embedding_width_validation(self):
        """Qwen3-VL DeepStack precomputed embeddings must accept concatenated
        hidden*(1+num_deepstack) widths and reject text-width-only tensors."""
        import asyncio
        from types import SimpleNamespace
        from transformers import (
            Qwen2VLImageProcessor,
            Qwen2VLProcessor,
            Qwen2VLVideoProcessor,
            Qwen3VLConfig,
        )
        from tokenizers import Tokenizer, models
        from transformers import PreTrainedTokenizerFast
        from sglang.srt.multimodal.processors.qwen_vl import QwenVLImageProcessor
        from sglang.srt.runtime_context import publish, reset_context
        from sglang.srt.server_args import ServerArgs

        vocab = {
            "<unk>": 0,
            "<|vision_start|>": 10,
            "<|image_pad|>": 11,
            "<|vision_end|>": 12,
            "<|video_pad|>": 13,
            "hi": 14,
        }
        tok = PreTrainedTokenizerFast(
            tokenizer_object=Tokenizer(models.WordLevel(vocab=vocab, unk_token="<unk>")),
            unk_token="<unk>",
            additional_special_tokens=[
                "<|vision_start|>",
                "<|image_pad|>",
                "<|vision_end|>",
                "<|video_pad|>",
            ],
        )
        hf_proc = Qwen2VLProcessor(
            image_processor=Qwen2VLImageProcessor(),
            tokenizer=tok,
            video_processor=Qwen2VLVideoProcessor(),
        )
        hf_cfg = Qwen3VLConfig(
            image_token_id=11,
            video_token_id=13,
            vision_start_token_id=10,
            vision_end_token_id=12,
            text_config={
                "hidden_size": 16,
                "num_hidden_layers": 4,
                "num_attention_heads": 2,
                "num_key_value_heads": 2,
                "intermediate_size": 32,
                "vocab_size": 64,
            },
            vision_config={
                "patch_size": 14,
                "spatial_merge_size": 2,
                "hidden_size": 16,
                "out_hidden_size": 16,
                "depth": 4,
                "num_heads": 2,
                "deepstack_visual_indexes": [0, 1, 2],
            },
        )
        server_args = ServerArgs(
            model_path="dummy", language_only=True, mm_process_config={}
        )
        reset_context()
        self.addCleanup(reset_context)
        publish(server_args, role="test")
        proc = QwenVLImageProcessor(hf_cfg, server_args, hf_proc, None)
        self.addCleanup(proc.shutdown)

        valid_ds = torch.ones((2, 64), dtype=torch.float32)
        out = asyncio.run(
            proc.process_mm_data_async(
                image_data=[
                    {
                        "format": "precomputed_embedding",
                        "feature": valid_ds,
                        "image_grid_thw": torch.tensor([[1, 2, 4]], dtype=torch.long),
                    }
                ],
                input_text=[14, 10, 11, 11, 12],
                request_obj=SimpleNamespace(video_data=None, audio_data=None),
            )
        )
        self.assertEqual(tuple(out.mm_items[0].precomputed_embeddings.shape), (2, 64))

        with self.assertRaisesRegex(ValueError, "hidden size 16, expected 64"):
            asyncio.run(
                proc.process_mm_data_async(
                    image_data=[
                        {
                            "format": "precomputed_embedding",
                            "feature": torch.ones((2, 16), dtype=torch.float32),
                            "image_grid_thw": torch.tensor([[1, 2, 4]], dtype=torch.long),
                        }
                    ],
                    input_text=[14, 10, 11, 11, 12],
                    request_obj=SimpleNamespace(video_data=None, audio_data=None),
                )
            )

    def test_qwen2_vl_precomputed_embedding_satisfies_scheduler_without_vision_tower(self):
        """Real QwenVLImageProcessor normalizes precomputed embeddings into
        precomputed_embeddings so scheduler selection succeeds without a vision tower."""
        import asyncio
        from types import SimpleNamespace
        from transformers import (
            Qwen2VLConfig,
            Qwen2VLImageProcessor,
            Qwen2VLProcessor,
            Qwen2VLVideoProcessor,
        )
        from tokenizers import Tokenizer, models
        from transformers import PreTrainedTokenizerFast
        from sglang.srt.managers.mm_schedule import _get_precomputed_embedding
        from sglang.srt.multimodal.modality import MultimodalInputFormat
        from sglang.srt.multimodal.processors.qwen_vl import QwenVLImageProcessor
        from sglang.srt.runtime_context import publish, reset_context
        from sglang.srt.server_args import ServerArgs

        vocab = {
            "<unk>": 0,
            "<|vision_start|>": 10,
            "<|image_pad|>": 11,
            "<|vision_end|>": 12,
            "<|video_pad|>": 13,
            "hi": 14,
        }
        tok = PreTrainedTokenizerFast(
            tokenizer_object=Tokenizer(models.WordLevel(vocab=vocab, unk_token="<unk>")),
            unk_token="<unk>",
            additional_special_tokens=[
                "<|vision_start|>",
                "<|image_pad|>",
                "<|vision_end|>",
                "<|video_pad|>",
            ],
        )
        hf_proc = Qwen2VLProcessor(
            image_processor=Qwen2VLImageProcessor(),
            tokenizer=tok,
            video_processor=Qwen2VLVideoProcessor(),
        )
        hf_cfg = Qwen2VLConfig(
            hidden_size=16,
            num_hidden_layers=1,
            num_attention_heads=2,
            num_key_value_heads=2,
            intermediate_size=32,
            vocab_size=64,
            image_token_id=11,
            video_token_id=13,
            vision_start_token_id=10,
            vision_end_token_id=12,
            vision_config={"patch_size": 14, "spatial_merge_size": 2, "hidden_size": 16, "depth": 1, "num_heads": 2},
        )
        server_args = ServerArgs(
            model_path="dummy", language_only=True, mm_process_config={}
        )
        reset_context()
        self.addCleanup(reset_context)
        publish(server_args, role="test")
        proc = QwenVLImageProcessor(hf_cfg, server_args, hf_proc, None)
        self.addCleanup(proc.shutdown)

        supplied = torch.arange(32, dtype=torch.float32).reshape(2, 16)
        out = asyncio.run(
            proc.process_mm_data_async(
                image_data=[
                    {
                        "format": "precomputed_embedding",
                        "feature": supplied,
                        "image_grid_thw": torch.tensor([[1, 2, 4]], dtype=torch.long),
                    }
                ],
                input_text=[14, 10, 11, 11, 12],
                request_obj=SimpleNamespace(video_data=None, audio_data=None),
            )
        )
        item = out.mm_items[0]
        self.assertEqual(item.format, MultimodalInputFormat.PRECOMPUTED_EMBEDDING)
        self.assertIsNone(item.feature)
        self.assertIsNotNone(item.precomputed_embeddings)
        selected = _get_precomputed_embedding(
            items=[item],
            items_size=[0, 1],
            items_offset_list=[0, 1],
            prefix_length=[0],
            extend_length=[len(out.input_ids)],
        )
        self.assertIsNotNone(selected)
        torch.testing.assert_close(selected, supplied, atol=0.0, rtol=0.0)

    def test_mixed_raw_and_precomputed_batch_splits_without_adaptive_dispatch(self):
        """Co-batched raw and precomputed requests must split cleanly even when
        adaptive dispatch is disabled, invoking vision only for the raw request."""
        from types import SimpleNamespace
        import torch.nn as nn
        from sglang.srt.managers.mm_schedule import init_mm_embedding_cache
        from sglang.srt.managers.mm_utils import general_mm_embed_routine
        from sglang.srt.model_executor.forward_batch_info import ForwardMode
        from sglang.srt.managers.req_types import MultimodalInputs
        from sglang.srt.multimodal.modality import MultimodalInputFormat
        from sglang.srt.runtime_context import publish, reset_context
        from sglang.srt.server_args import ServerArgs

        reset_context()
        self.addCleanup(reset_context)
        publish(
            ServerArgs(model_path="dummy", enable_adaptive_dispatch_to_encoder=False),
            role="test",
        )
        init_mm_embedding_cache(0)

        hidden = 8
        embed_tokens = nn.Embedding(32, hidden)
        nn.init.zeros_(embed_tokens.weight)
        raw_expected = torch.full((2, hidden), 3.0)
        precomp_expected = torch.full((2, hidden), 7.0)

        for order in (("raw_first", "precomp_second"), ("precomp_first", "raw_second")):
            with self.subTest(order=order):
                vision_calls = []

                class _Model:
                    def get_image_feature(self, items):
                        vision_calls.append(len(items))
                        for it in items:
                            assert it.precomputed_embeddings is None
                        return raw_expected

                class _LM:
                    def get_input_embeddings(self):
                        return embed_tokens

                    def __call__(self, input_ids, positions, forward_batch, input_embeds=None, **kw):
                        return input_embeds

                raw_item = MultimodalDataItem(
                    modality=Modality.IMAGE,
                    feature=torch.ones((2, 4)),
                    offsets=[(1, 2)],
                )
                raw_item.set_pad_value()
                precomp_item = MultimodalDataItem(
                    modality=Modality.IMAGE,
                    precomputed_embeddings=precomp_expected.clone(),
                    format=MultimodalInputFormat.PRECOMPUTED_EMBEDDING,
                    offsets=[(1, 2)],
                )
                precomp_item.set_pad_value()

                raw_mm = MultimodalInputs(mm_items=[raw_item], im_token_id=10)
                precomp_mm = MultimodalInputs(mm_items=[precomp_item], im_token_id=10)
                raw_ids = [1, raw_item.pad_value, raw_item.pad_value, 2]
                precomp_ids = [1, precomp_item.pad_value, precomp_item.pad_value, 2]

                if order[0] == "raw_first":
                    mm_list = [raw_mm, precomp_mm]
                    ids = torch.tensor(raw_ids + precomp_ids, dtype=torch.long)
                    first_exp, second_exp = raw_expected, precomp_expected
                else:
                    mm_list = [precomp_mm, raw_mm]
                    ids = torch.tensor(precomp_ids + raw_ids, dtype=torch.long)
                    first_exp, second_exp = precomp_expected, raw_expected

                fwd_batch = SimpleNamespace(
                    forward_mode=ForwardMode.EXTEND,
                    mm_inputs=mm_list,
                    extend_prefix_lens_cpu=[0, 0],
                    extend_seq_lens_cpu=[4, 4],
                    rids=["r0", "r1"],
                    spec_algorithm=None,
                    input_embeds=None,
                    contains_mm_inputs=lambda: True,
                )
                out = general_mm_embed_routine(
                    input_ids=ids,
                    forward_batch=fwd_batch,
                    language_model=_LM(),
                    multimodal_model=_Model(),
                    positions=torch.arange(8),
                )
                self.assertEqual(vision_calls, [1])
                torch.testing.assert_close(out[1:3], first_exp, atol=0.0, rtol=0.0)
                torch.testing.assert_close(out[5:7], second_exp, atol=0.0, rtol=0.0)

        # Mixed-modality batch: Request A has precomputed IMAGE + raw VIDEO,
        # Request B has raw IMAGE. Per-modality splitting must run cleanly in both orders.
        video_expected = torch.full((2, hidden), 11.0)
        for order in (("mixed_first", "raw_second"), ("raw_first", "mixed_second")):
            with self.subTest(mixed_modality_order=order):
                img_calls, vid_calls = [], []

                class _MultiModel:
                    def get_image_feature(self, items):
                        img_calls.append(len(items))
                        for it in items:
                            assert it.precomputed_embeddings is None
                        return raw_expected

                    def get_video_feature(self, items):
                        vid_calls.append(len(items))
                        for it in items:
                            assert it.precomputed_embeddings is None
                        return video_expected

                class _LM2:
                    def get_input_embeddings(self):
                        return embed_tokens

                    def __call__(self, input_ids, positions, forward_batch, input_embeds=None, **kw):
                        return input_embeds

                a_img = MultimodalDataItem(
                    modality=Modality.IMAGE,
                    precomputed_embeddings=precomp_expected.clone(),
                    format=MultimodalInputFormat.PRECOMPUTED_EMBEDDING,
                    offsets=[(1, 2)],
                )
                a_img.set_pad_value()
                a_vid = MultimodalDataItem(
                    modality=Modality.VIDEO,
                    feature=torch.ones((2, 4)),
                    offsets=[(4, 5)],
                )
                a_vid.set_pad_value()
                b_img = MultimodalDataItem(
                    modality=Modality.IMAGE,
                    feature=torch.ones((2, 4)),
                    offsets=[(1, 2)],
                )
                b_img.set_pad_value()

                mm_a = MultimodalInputs(
                    mm_items=[a_img, a_vid], im_token_id=10, video_token_id=11
                )
                mm_b = MultimodalInputs(mm_items=[b_img], im_token_id=10, video_token_id=11)
                ids_a = [1, a_img.pad_value, a_img.pad_value, 2, a_vid.pad_value, a_vid.pad_value]
                ids_b = [1, b_img.pad_value, b_img.pad_value, 2]
                if order[0] == "mixed_first":
                    mm_list = [mm_a, mm_b]
                    seq_lens = [6, 4]
                    ids = torch.tensor(ids_a + ids_b, dtype=torch.long)
                    exp_slices = ((1, 3, precomp_expected), (4, 6, video_expected), (7, 9, raw_expected))
                else:
                    mm_list = [mm_b, mm_a]
                    seq_lens = [4, 6]
                    ids = torch.tensor(ids_b + ids_a, dtype=torch.long)
                    exp_slices = ((1, 3, raw_expected), (5, 7, precomp_expected), (8, 10, video_expected))

                fwd_batch = SimpleNamespace(
                    forward_mode=ForwardMode.EXTEND,
                    mm_inputs=mm_list,
                    extend_prefix_lens_cpu=[0, 0],
                    extend_seq_lens_cpu=seq_lens,
                    rids=["r0", "r1"],
                    spec_algorithm=None,
                    input_embeds=None,
                    contains_mm_inputs=lambda: True,
                )
                out = general_mm_embed_routine(
                    input_ids=ids,
                    forward_batch=fwd_batch,
                    language_model=_LM2(),
                    multimodal_model=_MultiModel(),
                    positions=torch.arange(10),
                )
                self.assertEqual(img_calls, [1])
                self.assertEqual(vid_calls, [1])
                for s, e, exp in exp_slices:
                    torch.testing.assert_close(out[s:e], exp, atol=0.0, rtol=0.0)


if __name__ == "__main__":
    unittest.main()
