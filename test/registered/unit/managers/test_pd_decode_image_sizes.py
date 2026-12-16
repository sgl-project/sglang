import asyncio
import unittest
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock, Mock, patch

import torch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt.configs.model_config import ModelImpl
from sglang.srt.disaggregation.mode import FAKE_BOOTSTRAP_HOST
from sglang.srt.environ import envs
from sglang.srt.managers import io_struct, req_types, tokenizer_manager
from sglang.srt.models import registry
from sglang.srt.multimodal.image_size_uri import (
    ImageSizeSpec,
    build_decode_image_metadata_item,
    has_any_image_size_uri,
    is_image_size_uri,
    parse_image_size_uri,
    parse_image_size_uris,
)
from sglang.srt.multimodal.media_io import ImageData
from sglang.srt.multimodal.modality import Modality
from sglang.srt.multimodal.processors import base_processor, hash_executor
from sglang.srt.multimodal.processors.glm4v import Glm4vImageProcessor
from sglang.srt.multimodal.processors.minimax_m3_vl import MiniMaxM3VLProcessor
from sglang.srt.observability.req_time_stats import APIServerReqTimeStats
from sglang.srt.runtime_context import get_context
from sglang.srt.sampling.sampling_params import SamplingParams

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

_TM = tokenizer_manager.TokenizerManager
_SHA = "a" * 64
_OPT = type("MetadataOnly", (), {"supports_pd_decode_metadata_only_mm_inputs": True})
_PLAIN = type("Plain", (), {})
_CFG = {"disaggregation_mode": "decode", "disaggregation_transfer_backend": "mooncake"}


class TestImageSizeUri(CustomTestCase):
    def test_parse_valid_variants(self):
        s1 = parse_image_size_uri("sglang-image-size://1920x1080")
        self.assertEqual((s1.width, s1.height, s1.content_hash), (1920, 1080, None))

        s2 = parse_image_size_uri(f"sglang-image-size://640x480#sha256={_SHA.upper()}")
        self.assertEqual((s2.width, s2.height, s2.content_hash), (640, 480, _SHA))

        wrapped = ImageData(url=f"sglang-image-size://800x600#sha256={_SHA}", max_long_side_pixel=1024)
        self.assertTrue(is_image_size_uri(wrapped))
        s3 = parse_image_size_uri(wrapped)
        self.assertEqual((s3.width, s3.height, s3.content_hash), (800, 600, _SHA))
        self.assertIs(s3.raw_item, wrapped)

        dict_item = {"url": "sglang-image-size://320x240", "max_long_side_pixel": 512}
        self.assertTrue(has_any_image_size_uri([dict_item]))
        s4 = parse_image_size_uri(dict_item)
        self.assertEqual((s4.width, s4.height), (320, 240))

    def test_parse_rejects_invalid_and_mixed(self):
        for bad in [
            "sglang-image-size://0x100",
            "sglang-image-size://100x0",
            "sglang-image-size://-10x10",
            "sglang-image-size://100x200#sha256=nothex",
            "sglang-image-size://100x200#sha256=abcd",
            "https://example.com/a.png",
            "data:image/png;base64,AAAA",
        ]:
            with self.assertRaises(ValueError):
                parse_image_size_uri(bad)

        with self.assertRaises(ValueError):
            parse_image_size_uris(["sglang-image-size://100x100", "https://example.com/a.png"])

    def test_identity_deterministic_with_hash_and_unique_without(self):
        a = ImageSizeSpec(100, 200, _SHA).identity_bytes()
        b = ImageSizeSpec(100, 200, _SHA).identity_bytes()
        c = ImageSizeSpec(100, 201, _SHA).identity_bytes()
        self.assertEqual(a, b)
        self.assertNotEqual(a, c)

        u1 = ImageSizeSpec(100, 200, None).identity_bytes()
        u2 = ImageSizeSpec(100, 200, None).identity_bytes()
        self.assertNotEqual(u1, u2)


class _DummySizeProcessor(base_processor.BaseMultimodalProcessor):
    supports_image_size_only_decode = True

    def __init__(self):
        self.processor_fingerprint = "sha256:" + "11" * 32
        self.hash_executor = hash_executor.MultimodalHashExecutor()
        self.full_calls = 0
        self.size_calls = 0

    async def process_mm_data_async(self, **kwargs):
        self.full_calls += 1
        raise AssertionError("full process_mm_data_async should not be called")

    async def process_mm_data_from_image_sizes_async(
        self, image_sizes, input_text, request_obj, **kwargs
    ):
        self.size_calls += 1
        item = build_decode_image_metadata_item(
            spec=image_sizes[0],
            offsets=[(1, 2)],
            model_specific_data={"image_grid_thw": torch.tensor([[1, 2, 2]])},
        )
        return req_types.MultimodalProcessorOutput(
            input_ids=[1, 10, 10, 2],
            mm_items=[item],
            im_token_id=10,
        )


class TestTokenizerManagerDecodeImageSizes(CustomTestCase):
    def _make_mgr(self, *, proc=None, arch="Glm5NextForConditionalGeneration"):
        mgr = _TM.__new__(_TM)
        mgr.mm_processor = proc if proc is not None else _DummySizeProcessor()
        self.addCleanup(mgr.mm_processor.hash_executor.shutdown)
        mgr.mm_needs_remote_encoder = False
        mgr.preferred_sampling_params = mgr.tokenizer = mgr.tokenizer_ipc_name = None
        mgr.sampling_params_class = SamplingParams
        mgr._validate_one_request = mgr._validate_mm_limits = Mock()
        mgr.encoder_dispatch_ready = {}
        mgr.cuda_vmm_feature_transport = NS(prepare_for_dispatch_async=AsyncMock(return_value=[]))
        mgr.positional_embeds_transport = NS(prepare_for_dispatch=Mock(return_value=[]))
        mgr.rid_to_state = {
            "r1": NS(time_stats=APIServerReqTimeStats(), abort_sent=False)
        }
        mc = NS(
            quantization=None,
            context_len=128,
            token_id_vocab_size=128,
            is_multimodal=True,
            is_generation=True,
            model_impl=ModelImpl.SGLANG,
            hf_config=NS(architectures=[arch]),
            hf_text_config=NS(architectures=[arch]),
        )
        mgr.model_config = mc
        return mgr

    def test_decode_routes_to_image_size_fast_path(self):
        proc = _DummySizeProcessor()
        mgr = self._make_mgr(proc=proc)
        models = {
            "Glm5NextForConditionalGeneration": _OPT,
            "MiniMaxM3SparseForConditionalGeneration": _OPT,
            "DSparkMiniMaxDraftModel": _OPT,
        }
        with patch.dict(registry.ModelRegistry.models, models):
            with get_context().override_server_args(**_CFG) as mgr.server_args:
                mgr.init_pd_decode_mm_feature_support()
                self.assertTrue(mgr.supports_pd_decode_image_sizes)

                req = io_struct.GenerateReqInput(
                    rid="r1",
                    input_ids=[1, 10, 2],
                    image_data=[f"sglang-image-size://640x480#sha256={_SHA}"],
                    bootstrap_host="10.0.0.1",
                    bootstrap_room=42,
                    sampling_params={"max_new_tokens": 1},
                )
                req.normalize_batch_and_arguments()
                tok = asyncio.run(mgr._tokenize_one_request(req))

        self.assertEqual(proc.size_calls, 1)
        self.assertEqual(proc.full_calls, 0)
        self.assertEqual(list(tok.input_ids), [1, 10, 10, 2])
        self.assertEqual(len(tok.mm_inputs.mm_items), 1)
        self.assertIsNone(tok.mm_inputs.mm_items[0].feature)
        self.assertIsNotNone(tok.mm_inputs.mm_items[0].identity)
        self.assertIsNotNone(tok.mm_inputs.mm_items[0].pad_value)

    def test_fail_closed_on_prefill_fake_bootstrap_video_and_unsupported_model(self):
        models = {
            "Glm5NextForConditionalGeneration": _OPT,
            "PlainVLM": _PLAIN,
        }
        with patch.dict(registry.ModelRegistry.models, models):
            # 1. Prefill worker must reject sglang-image-size://
            mgr = self._make_mgr()
            with get_context().override_server_args(
                disaggregation_mode="prefill",
                disaggregation_transfer_backend="mooncake",
            ) as mgr.server_args:
                mgr.init_pd_decode_mm_feature_support()
                self.assertFalse(mgr.supports_pd_decode_image_sizes)
                req = io_struct.GenerateReqInput(
                    rid="r-p",
                    input_ids=[1, 10, 2],
                    image_data=["sglang-image-size://640x480"],
                    bootstrap_host="10.0.0.1",
                    bootstrap_room=42,
                )
                req.normalize_batch_and_arguments()
                with self.assertRaises(ValueError):
                    asyncio.run(mgr._tokenize_one_request(req))

            # 2. Decode with fake bootstrap or video_data must reject
            mgr = self._make_mgr()
            with get_context().override_server_args(**_CFG) as mgr.server_args:
                mgr.init_pd_decode_mm_feature_support()
                for extra in [
                    {"bootstrap_host": FAKE_BOOTSTRAP_HOST, "bootstrap_room": 42},
                    {"bootstrap_host": "10.0.0.1", "bootstrap_room": 42, "video_data": ["v.mp4"]},
                ]:
                    req = io_struct.GenerateReqInput(
                        rid="r-bad",
                        input_ids=[1, 10, 2],
                        image_data=["sglang-image-size://640x480"],
                        **extra,
                    )
                    req.normalize_batch_and_arguments()
                    with self.assertRaises(ValueError):
                        asyncio.run(mgr._tokenize_one_request(req))

            # 3. Unsupported model class must advertise False and reject
            mgr = self._make_mgr(arch="PlainVLM")
            with get_context().override_server_args(**_CFG) as mgr.server_args:
                mgr.init_pd_decode_mm_feature_support()
                self.assertFalse(mgr.supports_pd_decode_image_sizes)


class _MiniMaxFakeTokenizer:
    _VOCAB = {
        "]<]image[>[": 100,
        "]<]video[>[": 101,
        "]<]start of image[>[": 102,
        "]<]end of image[>[": 103,
    }

    def convert_tokens_to_ids(self, tok):
        return self._VOCAB[tok]

    def encode(self, text, add_special_tokens=False):
        out = []
        i = 0
        while i < len(text):
            matched = False
            for tok, tid in self._VOCAB.items():
                if text.startswith(tok, i):
                    out.append(tid)
                    i += len(tok)
                    matched = True
                    break
            if not matched:
                out.append(ord(text[i]))
                i += 1
        return out


class TestMiniMaxM3DecodeImageSizes(CustomTestCase):
    def _make_processor(self, max_pixels=None):
        proc = MiniMaxM3VLProcessor.__new__(MiniMaxM3VLProcessor)
        proc._processor = NS(
            tokenizer=_MiniMaxFakeTokenizer(),
            image_processor=NS(patch_size=14, merge_size=2),
        )
        proc.image_config = {} if max_pixels is None else {"max_pixels": max_pixels}
        proc.IM_TOKEN_ID = 100
        proc.VIDEO_TOKEN_ID = 101
        proc.IM_START_TOKEN_ID = 102
        proc.IM_END_TOKEN_ID = 103
        return proc

    def test_minimax_size_only_matches_grid_and_expansion(self):
        proc = self._make_processor()
        specs = [
            ImageSizeSpec(1120, 560, _SHA, raw_item={"url": "sglang-image-size://1120x560"}),
            ImageSizeSpec(
                2800,
                1400,
                _SHA,
                raw_item={
                    "url": "sglang-image-size://2800x1400",
                    "max_long_side_pixel": 1120,
                },
            ),
        ]
        # Both images align to 1120x560 -> patch_size=14 -> grid (1, 40, 80) -> merge_size=2 -> 800 tokens each
        out = asyncio.run(
            proc.process_mm_data_from_image_sizes_async(
                image_sizes=specs,
                input_text=[1, 100, 2, 100, 3],
                request_obj=NS(),
            )
        )
        expected_chunk = [102] + [100] * 800 + [103]
        self.assertEqual(out.input_ids, [1] + expected_chunk + [2] + expected_chunk + [3])
        self.assertEqual(len(out.mm_items), 2)
        self.assertIsNone(out.mm_items[0].feature)
        self.assertEqual(out.mm_items[0].offsets, [(2, 801)])
        self.assertEqual(out.mm_items[1].offsets, [(805, 1604)])
        self.assertEqual(
            out.mm_items[0].model_specific_data["image_grid_thw"].tolist(),
            [[1, 40, 80]],
        )


class TestGlm4vDecodeImageSizes(CustomTestCase):
    def test_glm5_next_size_only_computes_grid_expansion_and_mrope(self):
        proc = Glm4vImageProcessor.__new__(Glm4vImageProcessor)
        proc._processor = NS(
            tokenizer=Mock(),
            image_processor=NS(
                patch_size=14,
                merge_size=2,
                temporal_patch_size=2,
                patch_expand_factor=1,
                min_image_tokens=16,
                max_image_tokens=4096,
            ),
        )
        proc.mm_tokens = NS(image_token_id=50, video_token_id=51)
        proc.hf_config = NS(
            image_token_id=50,
            video_token_id=51,
            image_start_token_id=48,
            image_end_token_id=49,
            video_start_token_id=52,
            video_end_token_id=53,
            vision_config=NS(spatial_merge_size=2),
        )

        fake_pos = torch.zeros((3, 1, 10), dtype=torch.long)
        fake_delta = torch.tensor([[-4]], dtype=torch.long)
        specs = [ImageSizeSpec(280, 140, _SHA)]
        with patch(
            "sglang.srt.multimodal.processors.glm4v.MRotaryEmbedding.get_rope_index_glm4v",
            return_value=(fake_pos, fake_delta),
        ) as mock_rope:
            out = asyncio.run(
                proc.process_mm_data_from_image_sizes_async(
                    image_sizes=specs,
                    input_text=[1, 48, 50, 49, 2],
                    request_obj=NS(),
                )
            )

        # 280x140 -> aligned 280x140 -> grid (1, 10, 20) -> 50 merged tokens
        self.assertEqual(len(out.input_ids), 4 + 50)
        self.assertEqual(out.input_ids[2:52], [50] * 50)
        self.assertEqual(len(out.mm_items), 1)
        self.assertIsNone(out.mm_items[0].feature)
        self.assertEqual(out.mm_items[0].offsets, [(2, 51)])
        self.assertEqual(
            out.mm_items[0].model_specific_data["image_grid_thw"].tolist(),
            [[1, 10, 20]],
        )
        mock_rope.assert_called_once()
        self.assertTrue(torch.equal(out.mrope_position_delta, fake_delta))


if __name__ == "__main__":
    unittest.main()
