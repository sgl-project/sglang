import asyncio
import unittest
from types import SimpleNamespace as NS

import torch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt.layers.rotary_embedding import MRotaryEmbedding
from sglang.srt.mem_cache.base_prefix_cache import InsertParams, MatchPrefixParams
from sglang.srt.mem_cache.radix_cache import RadixCache, RadixKey
from sglang.srt.multimodal.image_size_uri import (
    ImageSizeSpec,
    has_any_image_size_uri,
    is_image_size_uri,
    parse_image_size_uri,
    parse_image_size_uris,
)
from sglang.srt.multimodal.media_io import ImageData
from sglang.srt.multimodal.processors.glm4v import Glm4vImageProcessor
from sglang.srt.multimodal.processors.minimax_m3_vl import MiniMaxM3VLProcessor
from sglang.srt.runtime_context import get_context

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

_SHA = "a" * 64


class TestImageSizeUri(CustomTestCase):
    def test_parse_valid_variants(self):
        s1 = parse_image_size_uri("sglang-image-size://1920x1080")
        self.assertEqual((s1.width, s1.height, s1.content_hash), (1920, 1080, None))

        s2 = parse_image_size_uri(f"sglang-image-size://640x480#sha256={_SHA.upper()}")
        self.assertEqual((s2.width, s2.height, s2.content_hash), (640, 480, _SHA))

        wrapped = ImageData(
            url=f"sglang-image-size://800x600#sha256={_SHA}", max_long_side_pixel=1024
        )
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
            parse_image_size_uris(
                ["sglang-image-size://100x100", "https://example.com/a.png"]
            )

    def test_identity_deterministic_with_hash_and_unique_without(self):
        a = ImageSizeSpec(100, 200, _SHA).identity_bytes(preprocess_key="k1")
        b = ImageSizeSpec(100, 200, _SHA).identity_bytes(preprocess_key="k1")
        c = ImageSizeSpec(100, 200, _SHA).identity_bytes(preprocess_key="k2")
        self.assertEqual(a, b)
        self.assertNotEqual(a, c)

        u1 = ImageSizeSpec(100, 200, None).identity_bytes()
        u2 = ImageSizeSpec(100, 200, None).identity_bytes()
        self.assertNotEqual(u1, u2)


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


class _GlmFakeTokenizer:
    _VOCAB = {
        "<|image|>": 50,
        "<|video|>": 51,
        "<|begin_of_image|>": 48,
        "<|end_of_image|>": 49,
    }

    def convert_tokens_to_ids(self, tok):
        return self._VOCAB.get(tok)

    def encode(self, text, add_special_tokens=False):
        return [self._VOCAB[text]] if text in self._VOCAB else [1]


def _override_server_args(test_case, mm_process_config=None):
    return test_case.enterContext(
        get_context().override_server_args(
            mm_process_config=mm_process_config or {},
        )
    )


class TestMiniMaxM3DecodeImageSizes(CustomTestCase):
    def _make_processor(self, image_config=None):
        fake_proc = NS(
            tokenizer=_MiniMaxFakeTokenizer(),
            image_processor=NS(patch_size=14, merge_size=2),
            video_processor=NS(patch_size=14, merge_size=2),
        )
        server_args = _override_server_args(
            self, {"image": dict(image_config)} if image_config else {}
        )
        proc = MiniMaxM3VLProcessor(
            NS(), server_args, fake_proc, transport_mode="default"
        )
        self.addCleanup(proc.hash_executor.shutdown)
        return proc

    def test_minimax_size_only_matches_grid_and_expansion(self):
        proc = self._make_processor()
        self.assertTrue(proc.supports_image_size_only_decode)
        specs = [
            ImageSizeSpec(
                1120, 560, _SHA, raw_item={"url": "sglang-image-size://1120x560"}
            ),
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
        # Both images align to 1120x560 -> patch_size=14 -> grid (1, 40, 80) -> 800 tokens each
        out = asyncio.run(
            proc.process_mm_data_from_image_sizes_async(
                image_sizes=specs,
                input_text=[1, 100, 2, 100, 3],
                request_obj=NS(),
            )
        )
        expected_chunk = [102] + [100] * 800 + [103]
        self.assertEqual(
            out.input_ids, [1] + expected_chunk + [2] + expected_chunk + [3]
        )
        self.assertEqual(len(out.mm_items), 2)
        self.assertIsNone(out.mm_items[0].feature)
        self.assertEqual(out.mm_items[0].offsets, [(2, 801)])
        self.assertEqual(out.mm_items[1].offsets, [(805, 1604)])
        self.assertEqual(
            out.mm_items[0].model_specific_data["image_grid_thw"].tolist(),
            [[1, 40, 80]],
        )

    def test_minimax_different_resize_params_isolated_in_radix_cache(self):
        proc = self._make_processor()
        s_560 = ImageSizeSpec(
            1120,
            560,
            _SHA,
            raw_item={
                "url": f"sglang-image-size://1120x560#sha256={_SHA}",
                "max_long_side_pixel": 560,
            },
        )
        s_1120 = ImageSizeSpec(
            1120,
            560,
            _SHA,
            raw_item={
                "url": f"sglang-image-size://1120x560#sha256={_SHA}",
                "max_long_side_pixel": 1120,
            },
        )
        out_560 = asyncio.run(
            proc.process_mm_data_from_image_sizes_async(
                image_sizes=[s_560], input_text=[1, 100, 2], request_obj=NS()
            )
        )
        out_1120 = asyncio.run(
            proc.process_mm_data_from_image_sizes_async(
                image_sizes=[s_1120], input_text=[1, 100, 2], request_obj=NS()
            )
        )
        self.assertNotEqual(out_560.mm_items[0].identity, out_1120.mm_items[0].identity)
        self.assertNotEqual(
            out_560.mm_items[0].pad_value, out_1120.mm_items[0].pad_value
        )

        # Verify RadixCache shares only the 2 non-image prefix tokens ([1, 102]).
        key_560 = list(
            out_560.build_padded_input_ids(out_560.input_ids, out_560.mm_items)
        )
        key_1120 = list(
            out_1120.build_padded_input_ids(out_1120.input_ids, out_1120.mm_items)
        )
        cache = RadixCache.create_simulated(page_size=1)
        cache.insert(InsertParams(key=RadixKey(key_560)))
        matched = cache.match_prefix(MatchPrefixParams(key=RadixKey(key_1120)))
        self.assertEqual(matched.device_prefix_len, 2)


class TestGlm4vDecodeImageSizes(CustomTestCase):
    def _make_processor(self, image_config=None):
        hf_config = NS(
            image_token_id=50,
            video_token_id=51,
            image_start_token_id=48,
            image_end_token_id=49,
            video_start_token_id=52,
            video_end_token_id=53,
            vision_config=NS(spatial_merge_size=2),
            rope_parameters={"mrope_section": [8, 12, 12]},
            to_dict=lambda: {
                "model_type": "glm4v",
                "architectures": ["Glm4vForConditionalGeneration"],
            },
        )
        fake_proc = NS(
            tokenizer=_GlmFakeTokenizer(),
            image_processor=NS(
                patch_size=14,
                merge_size=2,
                temporal_patch_size=2,
                patch_expand_factor=1,
                min_image_tokens=16,
                max_image_tokens=4096,
            ),
        )
        server_args = _override_server_args(
            self, {"image": dict(image_config)} if image_config else {}
        )
        proc = Glm4vImageProcessor(
            hf_config, server_args, fake_proc, transport_mode="default"
        )
        self.addCleanup(proc.hash_executor.shutdown)
        return proc

    def test_glm5_next_size_only_real_mrope_and_image_config_overrides(self):
        # 1. Default config: 560x280 -> grid [1, 20, 40] -> 200 tokens
        proc_default = self._make_processor()
        self.assertTrue(proc_default.supports_image_size_only_decode)
        out_default = asyncio.run(
            proc_default.process_mm_data_from_image_sizes_async(
                image_sizes=[ImageSizeSpec(560, 280, _SHA)],
                input_text=[1, 48, 50, 49, 2],
                request_obj=NS(),
            )
        )
        self.assertEqual(len(out_default.input_ids), 4 + 200)
        self.assertEqual(out_default.mm_items[0].offsets, [(2, 201)])
        self.assertEqual(
            out_default.mm_items[0].model_specific_data["image_grid_thw"].tolist(),
            [[1, 20, 40]],
        )
        # Verify real MRotaryEmbedding.get_rope_index_glm4v output matches directly.
        ref_pos, ref_delta = MRotaryEmbedding.get_rope_index_glm4v(
            input_ids=torch.tensor([out_default.input_ids], dtype=torch.long),
            hf_config=proc_default.hf_config,
            image_grid_thw=torch.tensor([[1, 20, 40]], dtype=torch.long),
            video_grid_thw=None,
            attention_mask=torch.ones(
                (1, len(out_default.input_ids)), dtype=torch.long
            ),
        )
        self.assertTrue(torch.equal(out_default.mrope_positions, ref_pos.squeeze(1)))
        self.assertTrue(torch.equal(out_default.mrope_position_delta, ref_delta))

        # 2. Override max_image_tokens=64 -> 560x280 shrinks to 50 tokens
        proc_small = self._make_processor({"max_image_tokens": 64})
        self.assertTrue(proc_small.supports_image_size_only_decode)
        # Even with identical hf_config and mm_process_config, differing effective
        # image_processor parameters must produce distinct processor fingerprints.
        from sglang.srt.multimodal.cache.identity import build_processor_fingerprint

        proc_alt = self._make_processor()
        proc_alt._processor.image_processor.max_image_tokens = 64
        self.assertNotEqual(
            build_processor_fingerprint(proc_default, proc_default.hf_config),
            build_processor_fingerprint(proc_alt, proc_alt.hf_config),
        )

        # HF image_processor.do_resize=False must disable size-only decode.
        proc_no_resize = self._make_processor()
        proc_no_resize._processor.image_processor.do_resize = False
        self.assertFalse(proc_no_resize.supports_image_size_only_decode)

        # Different local model mount paths (_name_or_path) must NOT change fingerprint.
        proc_path_a = self._make_processor()
        proc_path_b = self._make_processor()
        proc_path_a.hf_config.to_dict = lambda: {
            "model_type": "glm4v",
            "_name_or_path": "/mnt/node-a/glm",
        }
        proc_path_b.hf_config.to_dict = lambda: {
            "model_type": "glm4v",
            "_name_or_path": "/mnt/node-b/glm",
        }
        self.assertEqual(
            build_processor_fingerprint(proc_path_a, proc_path_a.hf_config),
            build_processor_fingerprint(proc_path_b, proc_path_b.hf_config),
        )
        out_small = asyncio.run(
            proc_small.process_mm_data_from_image_sizes_async(
                image_sizes=[ImageSizeSpec(560, 280, _SHA)],
                input_text=[1, 48, 50, 49, 2],
                request_obj=NS(),
            )
        )
        self.assertEqual(len(out_small.input_ids), 4 + 50)
        self.assertNotEqual(
            out_default.mm_items[0].identity, out_small.mm_items[0].identity
        )

        # 3. Override min_image_tokens=300 -> 560x280 enlarges to > 200 tokens
        proc_min = self._make_processor({"min_image_tokens": 300})
        self.assertTrue(proc_min.supports_image_size_only_decode)
        out_min = asyncio.run(
            proc_min.process_mm_data_from_image_sizes_async(
                image_sizes=[ImageSizeSpec(560, 280, _SHA)],
                input_text=[1, 48, 50, 49, 2],
                request_obj=NS(),
            )
        )
        self.assertGreater(len(out_min.input_ids) - 4, 200)

        # 4. Unsupported image_config (do_resize=False, merge_size, or unknown key) fails closed.
        self.assertFalse(
            self._make_processor({"do_resize": False}).supports_image_size_only_decode
        )
        self.assertFalse(
            self._make_processor({"merge_size": 4}).supports_image_size_only_decode
        )
        self.assertFalse(
            self._make_processor(
                {"custom_unknown_option": 1}
            ).supports_image_size_only_decode
        )

    def test_glm4v_non_mrope_model_returns_none_positions_and_fingerprint_differs(self):
        from sglang.srt.multimodal.cache.identity import build_processor_fingerprint

        proc_no_mrope = self._make_processor({})
        proc_no_mrope.hf_config.rope_scaling = None
        proc_no_mrope.hf_config.rope_parameters = None
        out = asyncio.run(
            proc_no_mrope.process_mm_data_from_image_sizes_async(
                image_sizes=[ImageSizeSpec(560, 280, _SHA)],
                input_text=[1, 48, 50, 49, 2],
                request_obj=NS(),
            )
        )
        self.assertIsNone(out.mrope_positions)
        self.assertIsNone(out.mrope_position_delta)

        # Heterogeneous max_image_tokens must produce distinct fingerprints so
        # sgl-router can reject mismatched P/D pairs.
        proc_default = self._make_processor({})
        fp_default = build_processor_fingerprint(proc_default, proc_default.hf_config)
        proc_small = self._make_processor({"max_image_tokens": 64})
        fp_small = build_processor_fingerprint(proc_small, proc_small.hf_config)
        self.assertNotEqual(fp_default, fp_small)


if __name__ == "__main__":
    unittest.main()
