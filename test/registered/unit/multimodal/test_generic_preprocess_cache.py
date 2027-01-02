"""Unit tests for generic multimodal preprocess caching across VLM processors."""

from __future__ import annotations

import asyncio
import contextlib
import gc
import io
import threading
import time
import unittest
import weakref
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
import transformers as tf
from PIL import ExifTags, Image
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast

from sglang.srt.environ import envs
from sglang.srt.multimodal.cache import (
    ADMIT_ALL,
    ADMIT_ON_REUSE,
    MultimodalPreprocessCache,
    snapshot_media,
)
from sglang.srt.multimodal.cache.identity import fast_uncached_media_identity
from sglang.srt.multimodal.media_artifacts.base import (
    MediaArtifactInput,
    build_image_artifact,
    build_image_mm_items,
)
from sglang.srt.multimodal.media_io import ImageData
from sglang.srt.multimodal.modality import Modality
from sglang.srt.multimodal.processors import (
    cohere2_vision,
    embedding_gemma2,
    gemma3,
    gemma3n,
    gemma4,
    glm4v,
    lfm2_vl,
    lfm3_vl,
    llava,
    minimax_m3_vl,
    mlama,
    mllama4,
    nemotron35_reranker,
    pixtral,
    whisper,
)
from sglang.srt.multimodal.processors.minimax_m31_media import MiniMaxM31ImageProcessor
from sglang.srt.runtime_context import publish, reset_context
from sglang.srt.server_args import ServerArgs
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=15, suite="base-a-test-cpu")

_NO_VIDEO = SimpleNamespace(video_data=None)


def _run(coro):
    return asyncio.run(coro)


def _no_call(obj, attr: str):
    return patch.object(obj, attr, side_effect=AssertionError(f"unexpected {attr}"))


class _Config:
    def __init__(self, **values):
        self._values = dict(values)
        self.__dict__.update(values)

    def to_dict(self):
        return {
            k: (v.to_dict() if isinstance(v, _Config) else v)
            for k, v in self._values.items()
        }


def _cfg(model_type: str, arch: str, **extra) -> _Config:
    return _Config(model_type=model_type, architectures=[arch], **extra)


class _CacheTestCase(CustomTestCase):
    def setUp(self):
        reset_context()
        self.addCleanup(reset_context)


def _png(w: int, h: int, seed: int) -> bytes:
    buf = io.BytesIO()
    arr = np.random.default_rng(seed).integers(0, 256, (h, w, 3), dtype=np.uint8)
    Image.fromarray(arr).save(buf, format="PNG")
    return buf.getvalue()


def _make_tok(
    specials: list[str] | dict[str, str],
    *,
    id_attrs: tuple[str, ...] = (),
    with_pad: bool = True,
) -> PreTrainedTokenizerFast:
    words = (
        "[UNK] [PAD] describe the screen then click and compare "
        "Here is original image here are some crops to help you see better"
    ).split()
    be = Tokenizer(
        models.WordLevel({w: i for i, w in enumerate(words)}, unk_token="[UNK]")
    )
    be.pre_tokenizer = pre_tokenizers.Whitespace()
    tok = PreTrainedTokenizerFast(
        tokenizer_object=be, unk_token="[UNK]", pad_token="[PAD]" if with_pad else None
    )
    vals = list(specials.values()) if isinstance(specials, dict) else specials
    tok.add_special_tokens({"additional_special_tokens": vals})
    if isinstance(specials, dict):
        for attr, t in specials.items():
            setattr(tok, attr, t)
        for attr in id_attrs:
            setattr(tok, f"{attr}_id", tok.convert_tokens_to_ids(specials[attr]))
    return tok


def _make_proc(tc: unittest.TestCase, cls, cfg: _Config, hf, **kw):
    skip_mm_pool = kw.pop("skip_mm_pool", None)
    kw.setdefault("mm_process_config", {})
    args = ServerArgs(
        model_path="dummy",
        image_processor_backend="pil",
        mm_preprocess_cache_size_mb=kw.pop("cache_mb", 0),
        mm_preprocess_cache_admission=kw.pop("admission", ADMIT_ON_REUSE),
        mm_processor_worker_num=1,
        **kw,
    )
    publish(args, role="tokenizer")
    pkw = {"skip_mm_pool": skip_mm_pool} if skip_mm_pool is not None else {}
    proc = cls(cfg, args, hf, "default", **pkw)
    tc.addCleanup(proc.shutdown)
    return proc


def _g4_call(p, xs, txt):
    return p.process_mm_data_async(
        image_data=xs, audio_data=None, input_text=txt, request_obj=_NO_VIDEO
    )


def _build_gemma3(
    tc: unittest.TestCase,
    *,
    image_seq_length: int = 4,
    do_pan_and_scan: bool = False,
    **kw,
):
    m = {
        "boi_token": "<start_of_image>",
        "eoi_token": "<end_of_image>",
        "image_token": "<image_soft_token>",
    }
    tok = _make_tok(m, id_attrs=tuple(m))
    hf = tf.Gemma3Processor(
        image_processor=tf.Gemma3ImageProcessor(do_pan_and_scan=do_pan_and_scan),
        tokenizer=tok,
        image_seq_length=image_seq_length,
    )
    cfg = _cfg(
        "gemma3",
        "Gemma3ForConditionalGeneration",
        **{f"{k}_index": getattr(tok, f"{k}_id") for k in m},
    )
    return _make_proc(tc, gemma3.Gemma3SGLangImageProcessor, cfg, hf, **kw)


def _build_gemma4(tc: unittest.TestCase, *, mm_feature_transport: str = "cpu", **kw):
    m = {
        "boi_token": "<|image>",
        "eoi_token": "<image|>",
        "image_token": "<|image|>",
        "video_token": "<|video|>",
        "boa_token": "<|audio>",
        "eoa_token": "<audio|>",
        "audio_token": "<|audio|>",
    }
    ids = ("boi_token", "eoi_token", "image_token", "video_token", "audio_token")
    tok = _make_tok(m, id_attrs=ids)
    hf = tf.Gemma4Processor(
        image_processor=tf.Gemma4ImageProcessor(),
        tokenizer=tok,
        feature_extractor=tf.Gemma4AudioFeatureExtractor(),
        video_processor=tf.Gemma4VideoProcessor(),
    )
    cfg = _cfg(
        "gemma4",
        "Gemma4ForConditionalGeneration",
        **{f"{k}_id": getattr(tok, f"{k}_id") for k in ids},
    )
    return _make_proc(
        tc,
        gemma4.Gemma4SGLangProcessor,
        cfg,
        hf,
        mm_feature_transport=mm_feature_transport,
        skip_mm_pool=(mm_feature_transport != "cpu"),
        **kw,
    )


def _assert_bit_exact(tc: unittest.TestCase, actual, expected) -> None:
    tc.assertEqual(actual.input_ids, expected.input_ids)
    tc.assertEqual(len(actual.mm_items), len(expected.mm_items))
    for it, w in zip(actual.mm_items, expected.mm_items):
        tc.assertEqual(
            (it.modality, it.offsets, it.feature.dtype, it.feature.shape),
            (w.modality, w.offsets, w.feature.dtype, w.feature.shape),
        )
        tc.assertTrue(torch.equal(it.feature, w.feature))
        tc.assertEqual(set(it.model_specific_data), set(w.model_specific_data))
        for k, wv in w.model_specific_data.items():
            gv = it.model_specific_data[k]
            (
                tc.assertTrue(torch.equal(gv, wv), k)
                if isinstance(wv, torch.Tensor)
                else tc.assertEqual(gv, wv, k)
            )
    for attr in ("mrope_positions", "mrope_position_delta"):
        wv, gv = getattr(expected, attr), getattr(actual, attr)
        tc.assertIsNone(gv) if wv is None else tc.assertTrue(torch.equal(gv, wv))


def _assert_detached(tc: unittest.TestCase, val) -> None:
    if isinstance(val, torch.Tensor):
        tc.assertEqual(
            (val.device.type, val.untyped_storage().nbytes()), ("cpu", val.nbytes)
        )
    elif isinstance(val, (dict, list, tuple)):
        for c in val.values() if isinstance(val, dict) else val:
            _assert_detached(tc, c)


def _assert_cache_detached(tc: unittest.TestCase, cache) -> None:
    for entry in cache._entries.values():
        for it in entry.value.items:
            _assert_detached(tc, (it.feature, it.model_specific_data))


def _fake_artifact(
    tag: str,
    feat: torch.Tensor,
    *,
    msd=None,
    retain=False,
    decode_fallback=False,
    cacheable=True,
):
    key = "sha256:" + tag * 64
    inp = MediaArtifactInput(
        key, key, Modality.IMAGE, None, retain=retain, decode_fallback=decode_fallback
    )
    return build_image_artifact(
        inp, [(feat, msd or {}, 1)], max_cache_size_bytes=1 << 20, cacheable=cacheable
    )


class TestGlm4vPreprocessCache(_CacheTestCase):
    def _build_glm(self, *, variant: str, use_mrope: bool = False, **kw):
        toks = {
            "image_token": "<|image|>",
            "video_token": "<|video|>",
            "image_start_token": "<|begin_of_image|>",
            "image_end_token": "<|end_of_image|>",
            "video_start_token": "<|begin_of_video|>",
            "video_end_token": "<|end_of_video|>",
        }
        tok = _make_tok(list(toks.values()))
        pfx = "Glm5Next" if variant == "glm5_next" else "Glm4v"
        hf = getattr(tf, f"{pfx}Processor")(
            image_processor=getattr(tf, f"{pfx}ImageProcessor")(),
            tokenizer=tok,
            video_processor=getattr(tf, f"{pfx}VideoProcessor")(),
        )
        cfg = _cfg(
            variant,
            "Glm4vForConditionalGeneration",
            **{f"{k}_id": tok.convert_tokens_to_ids(v) for k, v in toks.items()},
            vision_config=_Config(spatial_merge_size=2),
            rope_scaling={"mrope_section": [8, 12, 12]} if use_mrope else None,
            rope_parameters=None,
        )
        return _make_proc(self, glm4v.Glm4vImageProcessor, cfg, hf, **kw)

    def _run_glm(self, proc, imgs, prompt):
        return _run(proc.process_mm_data_async(imgs, prompt, _NO_VIDEO))

    def test_glm4v_and_glm5_next_conversation_bit_exact_and_reuse_admission(self):
        a, b, c = _png(112, 84, 1), _png(140, 112, 2), _png(84, 168, 3)
        t = "<|begin_of_image|><|image|><|end_of_image|>"
        turns = [
            ([a], f"describe {t}", [1], 0),
            ([a, b], f"describe {t} then {t}", [2], 2),
            ([a, b, c], f"describe {t} then {t} and {t}", [1], 3),
            ([a, b, c], f"compare {t} and {t} then {t}", [], 3),
        ]
        for variant, mrope in (("glm4v", True), ("glm5_next", False)):
            with self.subTest(variant=variant, use_mrope=mrope):
                off = self._build_glm(variant=variant, cache_mb=0, use_mrope=mrope)
                on = self._build_glm(variant=variant, cache_mb=64, use_mrope=mrope)
                off.bind_model_dtype(torch.bfloat16)
                on.bind_model_dtype(torch.bfloat16)
                calls, orig = [], on._processor.image_processor.preprocess

                def counted(*args, **kw):
                    calls.append(len(kw.get("images", args[0] if args else [])))
                    return orig(*args, **kw)

                ids, prev = {}, None
                with patch.object(
                    on._processor.image_processor, "preprocess", side_effect=counted
                ):
                    for imgs, p, w_calls, w_n in turns:
                        calls.clear()
                        got = self._run_glm(on, imgs, p)
                        _assert_bit_exact(self, got, self._run_glm(off, imgs, p))
                        self.assertEqual(
                            (calls, len(on.mm_preprocess_cache)), (w_calls, w_n)
                        )
                        for raw, it in zip(imgs, got.mm_items):
                            self.assertIsNotNone(it.identity)
                            self.assertIsNotNone(it.pad_value)
                            self.assertEqual(
                                ids.setdefault(raw, it.identity), it.identity
                            )
                            self.assertEqual(it.feature.dtype, torch.bfloat16)
                        prev = got
                hit = self._run_glm(on, turns[-1][0], turns[-1][1])
                for p_it, h_it in zip(prev.mm_items, hit.mm_items):
                    self.assertEqual(p_it.feature.data_ptr(), h_it.feature.data_ptr())
                _assert_cache_detached(self, on.mm_preprocess_cache)

    def test_glm4v_pretokenized_prompt_and_dtype_refresh(self):
        a, unused = _png(112, 84, 7), _png(112, 84, 8)
        t = "<|begin_of_image|><|image|><|end_of_image|>"
        off = self._build_glm(variant="glm4v", cache_mb=0)
        on = self._build_glm(variant="glm4v", cache_mb=64, admission=ADMIT_ALL)
        pids = off._encode_image_prompt(f"describe {t} click")
        _assert_bit_exact(
            self, self._run_glm(on, [a], pids), self._run_glm(off, [a], pids)
        )
        self.assertEqual(len(on.mm_preprocess_cache), 1)
        fp0 = on.processor_fingerprint
        on.bind_model_dtype(torch.bfloat16)
        self.assertNotEqual(on.processor_fingerprint, fp0)
        self.assertEqual(len(on.mm_preprocess_cache), 0)

        with _no_call(on._processor.image_processor, "preprocess"):
            for bad in ("describe screen", off._encode_image_prompt("describe screen")):
                with self.assertRaisesRegex(ValueError, "no <|image|> placeholder"):
                    self._run_glm(on, [unused], bad)
        self.assertEqual(len(on.mm_preprocess_cache), 0)

        mixed = f"describe {t} and <|begin_of_video|><|video|><|end_of_video|>"
        for bad in (mixed, off._encode_image_prompt(mixed)):
            with self.subTest(prompt_type=type(bad).__name__):
                with self.assertRaises(ValueError):
                    self._run_glm(on, [a], bad)


class TestMiniMaxM3PreprocessCache(_CacheTestCase):
    def _build_mm(
        self, *, m31: bool, feature_dtype: torch.dtype = torch.bfloat16, **kw
    ):
        tok = _make_tok(
            [
                "]<]image[>[",
                "]<]video[>[",
                "]<]start of image[>[",
                "]<]end of image[>[",
            ],
            with_pad=False,
        )
        img_p = (
            MiniMaxM31ImageProcessor(max_size=(672, 672))
            if m31
            else tf.MiniMaxM3VLImageProcessor()
        )
        hf = tf.MiniMaxM3VLProcessor(
            image_processor=img_p,
            tokenizer=tok,
            video_processor=tf.MiniMaxM3VLVideoProcessor(),
        )
        cfg = _cfg(
            "minimax_m3_vl",
            "MiniMaxM3SparseForConditionalGeneration",
            vision_config=_Config(spatial_merge_size=2),
        )
        proc = _make_proc(self, minimax_m3_vl.MiniMaxM3VLProcessor, cfg, hf, **kw)
        proc.feature_dtype = feature_dtype
        proc._refresh_processor_fingerprint()
        return proc

    def _run_mm(self, proc, imgs, prompt):
        return _run(proc.process_mm_data_async(imgs, None, prompt, _NO_VIDEO))

    def test_minimax_m3_and_m31_bit_exact_text_and_tokenized_prompts(self):
        a, b, t = _png(320, 224, 11), _png(448, 280, 12), "]<]image[>["
        for m31 in (False, True):
            with self.subTest(m31=m31):
                off, on = (
                    self._build_mm(m31=m31, cache_mb=0),
                    self._build_mm(m31=m31, cache_mb=64),
                )
                _assert_bit_exact(
                    self,
                    self._run_mm(on, [a], f"describe {t}"),
                    self._run_mm(off, [a], f"describe {t}"),
                )
                self.assertEqual(len(on.mm_preprocess_cache), 0)

                p2 = f"describe {t} then {t}"
                got2 = self._run_mm(on, [a, b], p2)
                _assert_bit_exact(self, got2, self._run_mm(off, [a, b], p2))
                self.assertEqual(len(on.mm_preprocess_cache), 2)

                p2_ids = off._tokenizer.encode(p2)
                with _no_call(on._processor, "image_processor"):
                    got3 = self._run_mm(on, [a, b], p2_ids)
                    got3_e = self._run_mm(on, [a, b], list(got3.input_ids))
                want3 = self._run_mm(off, [a, b], p2_ids)
                _assert_bit_exact(self, got3, want3)
                _assert_bit_exact(self, got3_e, want3)
                for p_it, h_it in zip(got2.mm_items, got3.mm_items):
                    self.assertEqual(
                        (p_it.identity, p_it.feature.data_ptr()),
                        (h_it.identity, h_it.feature.data_ptr()),
                    )

    def test_minimax_m3_per_item_max_long_side_pixel_key_isolation(self):
        raw, t = _png(640, 448, 21), "]<]image[>["
        off = self._build_mm(m31=True, cache_mb=0)
        on = self._build_mm(m31=True, cache_mb=64, admission=ADMIT_ALL)
        p = f"describe {t} then {t} and {t}"
        imgs = [
            ImageData(url=raw, max_long_side_pixel=252),
            ImageData(url=raw, max_long_side_pixel=448),
            ImageData(url=raw),
        ]
        want, miss, hit = (
            self._run_mm(off, imgs, p),
            self._run_mm(on, imgs, p),
            self._run_mm(on, imgs, p),
        )
        _assert_bit_exact(self, miss, want)
        _assert_bit_exact(self, hit, want)
        self.assertEqual(
            (len(on.mm_preprocess_cache), len({i.identity for i in hit.mm_items})),
            (3, 3),
        )
        self.assertEqual(
            [i.identity for i in miss.mm_items], [i.identity for i in hit.mm_items]
        )
        with self.assertRaises(ValueError):
            self._run_mm(
                on, [ImageData(url=raw, max_long_side_pixel=0)], f"describe {t}"
            )

    def test_minimax_m3_rejects_unmatched_video_markers_and_honors_worker_limit(self):
        a, b, t, vt = (
            _png(320, 224, 23),
            _png(320, 224, 24),
            "]<]image[>[",
            "]<]video[>[",
        )
        on = self._build_mm(m31=False, cache_mb=64, admission=ADMIT_ALL)
        mixed = f"describe {t} and {vt}"
        for bad in (mixed, on._tokenizer.encode(mixed)):
            with self.subTest(prompt_type=type(bad).__name__):
                with self.assertRaises(ValueError):
                    self._run_mm(on, [a], bad)

        self.assertIsNone(on.mm_processor_executor)
        lock, active, max_active = threading.Lock(), 0, 0
        orig = on._processor.image_processor.preprocess

        def tracked(*args, **kw):
            nonlocal active, max_active
            with lock:
                active += 1
                max_active = max(max_active, active)
            try:
                time.sleep(0.03)
                return orig(*args, **kw)
            finally:
                with lock:
                    active -= 1

        async def run_two():
            return await asyncio.gather(
                on.process_mm_data_async([a], None, f"describe {t}", _NO_VIDEO),
                on.process_mm_data_async([b], None, f"describe {t}", _NO_VIDEO),
            )

        with patch.object(
            on._processor.image_processor, "preprocess", side_effect=tracked
        ):
            outs = _run(run_two())
        self.assertEqual((len(outs), max_active), (2, 1))


class TestGenericBaseProcessorImageCache(_CacheTestCase):
    def _pair(self, build_fn):
        return build_fn(0), build_fn(64)

    def _init(self, cls, cfg, hf, mb: int):
        return _make_proc(self, cls, cfg, hf, cache_mb=mb, admission=ADMIT_ALL)

    def _assert_framed_ids(self, off, on, img, prompt, toks, call=None):
        call = call or (lambda p, xs, txt: p.process_mm_data_async(xs, txt, _NO_VIDEO))
        pids = off._tokenizer.encode(prompt, add_special_tokens=False)
        with envs.SGLANG_MM_AVOID_RETOKENIZE.override(True):
            want, miss = _run(call(off, [img], pids)), _run(call(on, [img], pids))
            with _no_call(on._processor, "_process_images"):
                hit = _run(call(on, [img], pids))
        for tok in toks:
            self.assertIn(off._tokenizer.convert_tokens_to_ids(tok), want.input_ids)
        self.assertEqual((len(miss.mm_items), len(miss.mm_items[0].offsets)), (1, 1))
        _assert_bit_exact(self, miss, want)
        _assert_bit_exact(self, hit, want)

    def _run_parity(self, off, on, imgs, prompt, call=None):
        call = call or (lambda p, xs, txt: p.process_mm_data_async(xs, txt, _NO_VIDEO))
        want, miss = _run(call(off, imgs, prompt)), _run(call(on, imgs, prompt))
        _assert_bit_exact(self, miss, want)
        self.assertEqual(len(on.mm_preprocess_cache), len(imgs))
        with _no_call(on._processor, "_process_images"):
            hit = _run(call(on, imgs, prompt))
        _assert_bit_exact(self, hit, want)
        self.assertEqual(
            [i.identity for i in miss.mm_items], [i.identity for i in hit.mm_items]
        )
        for it in hit.mm_items:
            self.assertIsNotNone(it.identity)
            self.assertIsNotNone(it.pad_value)
        _assert_cache_detached(self, on.mm_preprocess_cache)
        return miss, hit

    @staticmethod
    def _pair_imgs(seed: int) -> list[bytes]:
        return [_png(1200, 800, seed), _png(500, 1400, seed + 1)]

    @staticmethod
    def _two_tok_prompt(tok: str) -> str:
        return f"describe {tok} and {tok} click"

    def test_gemma3_default_and_pan_and_scan_bit_exact(self):
        imgs = [_png(448, 224, 31), _png(224, 448, 32)]
        for pns in (False, True):
            with self.subTest(do_pan_and_scan=pns):
                off, on = self._pair(
                    lambda mb: _build_gemma3(
                        self, cache_mb=mb, admission=ADMIT_ALL, do_pan_and_scan=pns
                    )
                )
                self._run_parity(
                    off, on, imgs, self._two_tok_prompt("<start_of_image>")
                )

    def test_gemma4_with_image_position_ids_bit_exact(self):
        off, on = self._pair(
            lambda mb: _build_gemma4(self, cache_mb=mb, admission=ADMIT_ALL)
        )
        miss, _ = self._run_parity(
            off,
            on,
            [_png(320, 240, 41), _png(240, 360, 42)],
            self._two_tok_prompt("<|image|>"),
            _g4_call,
        )
        self.assertIn("image_position_ids", miss.mm_items[0].model_specific_data)

    def test_cohere2_vision_multitile_bit_exact(self):
        def build(mb):
            tok = _make_tok(
                {
                    "boi_token": "<|START_OF_IMG|>",
                    "eoi_token": "<|END_OF_IMG|>",
                    "image_token": "<|IMG_PATCH|>",
                    "img_line_break_token": "<|IMG_LINE_BREAK|>",
                },
                id_attrs=("image_token",),
            )
            hf = tf.Cohere2VisionProcessor(
                image_processor=tf.Cohere2VisionImageProcessor(),
                tokenizer=tok,
                patch_size=2,
            )
            return self._init(
                cohere2_vision.Cohere2VisionSGLangImageProcessor,
                _cfg("cohere2_vision", "Cohere2VisionForConditionalGeneration"),
                hf,
                mb,
            )

        off, on = self._pair(build)
        miss, _ = self._run_parity(
            off, on, self._pair_imgs(51), self._two_tok_prompt("<|IMG_PATCH|>")
        )
        self.assertEqual(
            (len(miss.mm_items), len({i.identity for i in miss.mm_items})), (11, 11)
        )
        self._assert_framed_ids(
            off,
            on,
            _png(224, 224, 53),
            "describe <|IMG_PATCH|> click",
            ("<|START_OF_IMG|>", "<|IMG_LINE_BREAK|>", "<|END_OF_IMG|>"),
        )

    def test_mllama4_multitile_bit_exact(self):
        def build(mb):
            tok = _make_tok(
                "<|image|> <|image_start|> <|image_end|> <|patch|> <|tile_x_separator|> <|tile_y_separator|>".split()
            )
            hf = tf.Llama4Processor(
                image_processor=tf.Llama4ImageProcessor(),
                tokenizer=tok,
                patch_size=14,
                pixel_shuffle_ratio=0.5,
            )
            tid = tok.convert_tokens_to_ids
            cfg = _cfg(
                "llama4",
                "Llama4ForConditionalGeneration",
                boi_token_index=tid("<|image_start|>"),
                eoi_token_index=tid("<|image_end|>"),
                image_token_index=tid("<|patch|>"),
            )
            return self._init(mllama4.Mllama4ImageProcessor, cfg, hf, mb)

        off, on = self._pair(build)
        miss, _ = self._run_parity(
            off,
            on,
            self._pair_imgs(61),
            self._two_tok_prompt("<|image|>"),
            lambda p, xs, txt: p.process_mm_data_async(xs, txt),
        )
        self.assertEqual(
            (len(miss.mm_items), len({i.identity for i in miss.mm_items})), (24, 24)
        )

    def test_pixtral_unpadded_multi_row_offsets_bit_exact(self):
        def build(mb):
            tok = _make_tok(["[IMG]", "[IMG_BREAK]", "[IMG_END]", "<pad>"])
            hf = tf.PixtralProcessor(
                image_processor=tf.PixtralImageProcessor(),
                tokenizer=tok,
                patch_size=16,
                spatial_merge_size=1,
            )
            cfg = _cfg(
                "pixtral",
                "PixtralForConditionalGeneration",
                image_token_index=tok.convert_tokens_to_ids("[IMG]"),
                vision_config=_Config(
                    image_size=1024, patch_size=16, spatial_merge_size=1
                ),
            )
            return self._init(pixtral.PixtralProcessor, cfg, hf, mb)

        off, on = self._pair(build)
        miss, _ = self._run_parity(
            off, on, self._pair_imgs(71), self._two_tok_prompt("[IMG]")
        )
        self.assertEqual(
            [tuple(i.feature.shape) for i in miss.mm_items],
            [(1, 3, 688, 1024), (1, 3, 1024, 368)],
        )
        self.assertGreater(len(miss.mm_items[0].offsets), 1)
        self._assert_framed_ids(
            off, on, _png(64, 16, 73), "describe [IMG] click", ("[IMG_END]",)
        )

    def test_lfm2_vl_naflex_multitile_bit_exact(self):
        def build(mb):
            rc = [
                f"<|img_row_{r}_col_{c}|>" for r in range(1, 10) for c in range(1, 10)
            ]
            tok = _make_tok(
                ["<image>", "<|image_start|>", "<|image_end|>", "<|img_thumbnail|>"]
                + rc
            )
            hf = tf.Lfm2VlProcessor(
                image_processor=tf.Lfm2VlImageProcessor(), tokenizer=tok
            )
            cfg = _cfg(
                "lfm2_vl",
                "Lfm2VlForConditionalGeneration",
                image_token_id=tok.convert_tokens_to_ids("<image>"),
            )
            return self._init(lfm2_vl.Lfm2VlImageProcessor, cfg, hf, mb)

        off, on = self._pair(build)
        call = lambda p, xs, txt: p.process_mm_data_async(xs, None, txt, _NO_VIDEO)
        miss, _ = self._run_parity(
            off, on, self._pair_imgs(81), self._two_tok_prompt("<image>"), call
        )
        self.assertEqual(len(miss.mm_items), 11)
        for k in ("pixel_attention_mask", "spatial_shapes"):
            self.assertIn(k, miss.mm_items[0].model_specific_data)
        self._assert_framed_ids(
            off,
            on,
            _png(224, 224, 83),
            "describe <image> click",
            ("<|image_start|>", "<|image_end|>"),
            call=call,
        )

    def test_lfm3_vl_dynamic_resolution_bit_exact(self):
        imgs = [_png(168, 112, 91), _png(112, 224, 92)]

        def build(mb):
            m = {"image_token": "<|image|>", "video_token": "<|video|>"}
            tok = _make_tok(m, id_attrs=tuple(m))
            hf = tf.Qwen2VLProcessor(
                image_processor=tf.Qwen2VLImageProcessor(),
                tokenizer=tok,
                video_processor=tf.Qwen2VLVideoProcessor(),
            )
            for k, v in m.items():
                setattr(hf, k, v)
                setattr(hf, f"{k}_id", getattr(tok, f"{k}_id"))
            cfg = _cfg(
                "lfm3_vl",
                "Lfm3VlForConditionalGeneration",
                image_token_id=tok.image_token_id,
                video_token_id=tok.video_token_id,
            )
            return self._init(lfm3_vl.Lfm3VlImageProcessor, cfg, hf, mb)

        off, on = self._pair(build)
        call = lambda p, xs, txt: p.process_mm_data_async(xs, None, txt, _NO_VIDEO)
        prompt = self._two_tok_prompt("<|image|>")
        self._run_parity(off, on, imgs, prompt, call)
        adj = _run(call(on, imgs, "describe <|image|><|image|> click"))
        self.assertEqual(
            (len(adj.mm_items), adj.mm_items[0].offsets[0][1] + 1),
            (2, adj.mm_items[1].offsets[0][0]),
        )
        self.assertEqual(
            adj.input_ids,
            _run(call(off, imgs, "describe <|image|><|image|> click")).input_ids,
        )
        ids = off._tokenizer.encode(prompt, add_special_tokens=False)
        with (
            envs.SGLANG_MM_AVOID_RETOKENIZE.override(True),
            _no_call(on._processor, "get_text_with_replacements"),
        ):
            _assert_bit_exact(
                self, _run(call(on, imgs, ids)), _run(call(off, imgs, ids))
            )


class TestGenericPreprocessCacheSafetyAndOomGates(_CacheTestCase):
    def _g3(self, cache_mb: int = 64, admission: str = ADMIT_ALL, **kw):
        return _build_gemma3(self, cache_mb=cache_mb, admission=admission, **kw)

    def _run_g3(self, proc, imgs, prompt: str = "describe <start_of_image>"):
        return _run(proc.process_mm_data_async(imgs, prompt, _NO_VIDEO))

    def test_zero_retention_for_unique_single_turn_images_under_reuse_admission(self):
        proc = self._g3(admission=ADMIT_ON_REUSE)
        for seed in range(5):
            self._run_g3(proc, [_png(112, 112, 100 + seed)])
        s = proc.mm_preprocess_cache.stats()
        self.assertEqual((s["entries"], s["size_bytes"], s["declined"]), (0, 0, 5))

    def test_budget_is_split_across_tokenizer_workers_and_strictly_bounded(self):
        proc = self._g3(cache_mb=8, tokenizer_worker_num=4)
        budget = 2 << 20
        self.assertEqual(proc.mm_preprocess_cache.max_size_bytes, budget)
        for seed in range(6):
            self._run_g3(proc, [_png(224, 224, 200 + seed)])
        s = proc.mm_preprocess_cache.stats()
        self.assertLessEqual(s["size_bytes"], budget)
        self.assertGreater(s["evictions"], 0)

    def test_key_sensitivity_to_bytes_kwargs_and_processor_config(self):
        a = self._g3(image_seq_length=4)
        b = self._g3(image_seq_length=8)
        c = self._g3(image_seq_length=4, do_pan_and_scan=True)
        self.assertEqual(len({p.processor_fingerprint for p in (a, b, c)}), 3)
        r1, r2 = _png(112, 112, 301), _png(112, 112, 302)
        outs = [
            self._run_g3(a, [ImageData(url=r1, detail="low")]),
            self._run_g3(a, [ImageData(url=r1, detail="high")]),
            self._run_g3(a, [ImageData(url=r2, detail="low")]),
        ]
        self.assertEqual(
            (len(a.mm_preprocess_cache), len({o.mm_items[0].identity for o in outs})),
            (3, 3),
        )

    def test_device_feature_never_stored_in_cache_and_zero_d2h_when_unretained(self):
        dev_t = torch.empty((4, 4), device="meta")
        grid = {"grid": torch.tensor([[1, 2, 2]])}
        cpy = "sglang.srt.multimodal.media_artifacts.base.copy_to_host"
        with patch(cpy, side_effect=AssertionError("unretained must not D2H")):
            self.assertIsNone(_fake_artifact("a", dev_t, msd=grid).cache_value())
        with patch(cpy, return_value=torch.ones((4, 4))) as mcopy:
            ret = _fake_artifact("a", dev_t, msd=grid, retain=True)
        mcopy.assert_called_once()
        cv = ret.cache_value()
        self.assertEqual(
            (ret.feature.device.type, cv.feature.device.type), ("meta", "cpu")
        )
        cache = MultimodalPreprocessCache(max_size_bytes=1 << 20, admission=ADMIT_ALL)
        self.assertFalse(cache.put("raw-device", ret))
        self.assertTrue(cache.put("host-copy", cv))

    def test_gemma4_partial_hit_mixes_cpu_hit_and_device_miss_under_cuda_ipc(self):
        a, b = _png(320, 240, 410), _png(320, 240, 411)
        prompt = "describe <|image|> and <|image|> click"
        off = _build_gemma4(self, cache_mb=0, admission=ADMIT_ALL)
        want = _run(_g4_call(off, [a, b], prompt))
        on = _build_gemma4(
            self, cache_mb=64, admission=ADMIT_ALL, mm_feature_transport="cuda_ipc"
        )
        self.assertTrue(
            on.keep_mm_features_on_device and on._feature_transport.use_cuda_ipc
        )
        hmap, wrapped, batches, orig = {}, [], [], on._processor._process_images

        def dev_proc(imgs, **kw):
            batches.append(len(imgs))
            out, reps = orig(imgs, **kw)
            for k in ("pixel_values", "image_position_ids"):
                if isinstance(out.get(k), torch.Tensor):
                    m = torch.empty(out[k].shape, dtype=out[k].dtype, device="meta")
                    hmap[id(m)], out[k] = out[k].clone(), m
            return out, reps

        def fake_wrap(items):
            wrapped.extend(
                id(i.feature)
                for i in items
                if isinstance(i.feature, torch.Tensor)
                and i.feature.device.type != "cpu"
            )
            return items

        with (
            patch.object(
                on, "_inline_base_gpu_context", side_effect=contextlib.nullcontext
            ),
            patch.object(on, "_prepare_mm_items_for_transport", side_effect=fake_wrap),
            patch.object(on._processor, "_process_images", side_effect=dev_proc),
            patch(
                "sglang.srt.multimodal.media_artifacts.base.copy_to_host",
                side_effect=lambda t: t if t.device.type == "cpu" else hmap[id(t)],
            ),
        ):
            warm = _run(_g4_call(on, [a], "describe <|image|>"))
            w_dev = warm.mm_items[0].feature.device.type
            self.assertEqual(
                (batches, len(on.mm_preprocess_cache), w_dev, len(wrapped)),
                ([1], 1, "meta", 1),
            )
            batches.clear()
            wrapped.clear()
            part = _run(_g4_call(on, [a, b], prompt))

        self.assertEqual(
            (batches, len(on.mm_preprocess_cache), part.input_ids),
            ([1], 2, want.input_ids),
        )
        self.assertEqual(
            [i.offsets for i in part.mm_items], [i.offsets for i in want.mm_items]
        )
        self.assertEqual(wrapped, [id(part.mm_items[1].feature)])
        for it, w, dev, to_h in (
            (part.mm_items[0], want.mm_items[0], "cpu", lambda t: t),
            (part.mm_items[1], want.mm_items[1], "meta", lambda t: hmap[id(t)]),
        ):
            p_k = "image_position_ids"
            for t, wt in (
                (it.feature, w.feature),
                (it.model_specific_data[p_k], w.model_specific_data[p_k]),
            ):
                self.assertEqual(t.device.type, dev)
                self.assertTrue(torch.equal(to_h(t), wt))
        _assert_cache_detached(self, on.mm_preprocess_cache)

    def test_paired_shm_rebind_and_demote_updates_all_artifact_items(self):
        cache = MultimodalPreprocessCache(max_size_bytes=1 << 20, admission=ADMIT_ALL)
        t0, t1 = (
            torch.arange(16, dtype=torch.float32),
            torch.arange(16, 32, dtype=torch.float32),
        )
        s0, s1, w0, w1 = t0.clone(), t1.clone(), weakref.ref(t0), weakref.ref(t1)
        key = "sha256:" + "d" * 64
        art = build_image_artifact(
            MediaArtifactInput(key, key, Modality.IMAGE, None),
            [(t0, {"tile": 0}, 1), (t1, {"tile": 1}, 1)],
            max_cache_size_bytes=1 << 20,
        )
        self.assertTrue(cache.put("multi", art))
        del art
        for old, shm in ((t0, s0), (t1, s1)):
            self.assertTrue(cache.replace_feature_tensor(old, shm))
        del old, t0, t1
        gc.collect()
        self.assertEqual((w0(), w1()), (None, None))
        items = build_image_mm_items([cache.get("multi")], [(0, 1), (2, 3)])
        self.assertIs(items[0].feature, s0)
        self.assertIs(items[1].feature, s1)
        self.assertTrue(cache.demote_feature_tensor(s0))
        dem = cache.get("multi")
        self.assertIsNot(dem.items[0].feature, s0)
        self.assertIs(dem.feature, dem.items[0].feature)
        self.assertTrue(torch.equal(dem.items[0].feature, s0))
        self.assertIs(dem.items[1].feature, s1)
        cache.pop("multi")
        self.assertEqual(cache._tensor_keys, {})

    def test_gpu_oom_cpu_fallback_does_not_pollute_cache_or_reuse_gpu_identity(self):
        proc, raw, calls, fail = self._g3(), _png(112, 112, 401), [], True
        orig = proc._processor._process_images

        def maybe_oom(imgs, **kw):
            calls.append(kw.get("device"))
            if kw.pop("device", None) == "cuda:0" and fail:
                raise torch.OutOfMemoryError("CUDA out of memory")
            return orig(imgs, **kw)

        with (
            patch.object(proc, "_processor_call_device", return_value="cuda:0"),
            patch.object(
                proc,
                "_temporary_fast_processor_cuda_pool",
                side_effect=lambda _: contextlib.nullcontext(),
            ),
            patch.object(proc._processor, "_process_images", side_effect=maybe_oom),
        ):
            fb = self._run_g3(proc, [raw])
            self.assertEqual(
                (calls, len(proc.mm_preprocess_cache)), (["cuda:0", "cpu"], 0)
            )
            fail = False
            gpu = self._run_g3(proc, [raw])
        self.assertEqual(len(proc.mm_preprocess_cache), 1)
        self.assertNotEqual(fb.mm_items[0].identity, gpu.mm_items[0].identity)
        self.assertNotEqual(fb.mm_items[0].pad_value, gpu.mm_items[0].pad_value)
        p = _fake_artifact("b", torch.ones((2, 2)), retain=True)
        fa = _fake_artifact("b", torch.ones((2, 2)), retain=True, decode_fallback=True)
        fb2 = _fake_artifact(
            "b", torch.zeros((2, 2)), retain=True, decode_fallback=True
        )
        self.assertIsNone(fa.cache_value())
        self.assertEqual(len({p.feature_hash, fa.feature_hash, fb2.feature_hash}), 3)

    def test_pil_exif_orientation_separates_cache_keys_and_preserves_rotation(self):
        px = np.zeros((32, 32, 3), dtype=np.uint8)
        px[:16, :, 0], px[16:, :, 2] = 255, 255
        ori_tag = ExifTags.Base.Orientation

        def pil_ori(ori: int) -> Image.Image:
            img = Image.fromarray(px.copy())
            ex = img.getexif()
            ex[ori_tag] = ori
            img.info["exif"] = ex.tobytes()
            return img

        o1, o3 = pil_ori(1), pil_ori(3)
        self.assertNotEqual(
            snapshot_media(o1).content_digest, snapshot_media(o3).content_digest
        )
        self.assertNotEqual(
            fast_uncached_media_identity(o1, artifact_key="k"),
            fast_uncached_media_identity(o3, artifact_key="k"),
        )
        off, on, p = (
            self._g3(0),
            self._g3(),
            "describe <start_of_image> and <start_of_image>",
        )
        got = self._run_g3(on, [o1, o3], p)
        _assert_bit_exact(self, got, self._run_g3(off, [o1, o3], p))
        self.assertFalse(torch.equal(got.mm_items[0].feature, got.mm_items[1].feature))
        self.assertEqual(len(on.mm_preprocess_cache), 2)
        self.assertNotEqual(got.mm_items[0].identity, got.mm_items[1].identity)

        buf = io.BytesIO()
        o3.save(buf, format="JPEG", exif=o3.info["exif"])
        jpeg_reset = Image.open(io.BytesIO(buf.getvalue()))
        jpeg_reset.getexif()[ori_tag] = 1
        pil_live_3 = Image.fromarray(px.copy())
        pil_live_3.getexif()[ori_tag] = 3
        for img, want_o in ((jpeg_reset, 1), (pil_live_3, 3)):
            s = snapshot_media(img)
            self.assertEqual(
                (s.data.getexif().get(ori_tag), s.data.copy().getexif().get(ori_tag)),
                (want_o, want_o),
            )
        _assert_bit_exact(
            self,
            self._run_g3(on, [jpeg_reset, pil_live_3], p),
            self._run_g3(off, [jpeg_reset, pil_live_3], p),
        )

    def test_skip_compute_hash_assigns_fresh_identity_on_cache_hit(self):
        proc, raw = self._g3(), _png(112, 112, 455)
        with envs.SGLANG_MM_SKIP_COMPUTE_HASH.override(True):
            first = self._run_g3(proc, [raw])
            proc.finalize_cache_identities(first)
            with _no_call(proc._processor, "_process_images"):
                second = self._run_g3(proc, [raw])
            proc.finalize_cache_identities(second)
            with patch(
                "sglang.srt.multimodal.media_artifacts.base.resolve_multimodal_item_hashes",
                side_effect=AssertionError("skip-hash fallback must not hash tensors"),
            ):
                meta = torch.empty((4, 4), device="meta")
                fa = _fake_artifact("c", meta, decode_fallback=True, cacheable=False)
                fb = _fake_artifact("c", meta, cacheable=False)
            self.assertNotEqual(fa.feature_hash, fb.feature_hash)
        self.assertNotEqual(first.mm_items[0].identity, second.mm_items[0].identity)
        self.assertNotEqual(first.mm_items[0].pad_value, second.mm_items[0].pad_value)

    def test_trusted_content_hash_via_context_skips_reading_source(self):
        proc, raw = self._g3(trust_mm_content_hashes=True), _png(112, 112, 501)
        first = self._run_g3(proc, [raw])
        with proc.using_mm_content_hashes([snapshot_media(raw).content_digest]):
            second = self._run_g3(proc, ["unread-source-not-fetched"])
        _assert_bit_exact(self, second, first)
        self.assertEqual(
            second.mm_items[0].feature.data_ptr(), first.mm_items[0].feature.data_ptr()
        )

    def test_error_releases_all_inflight_claims(self):
        proc, good = self._g3(), _png(112, 112, 601)
        with self.assertRaises(ValueError):
            self._run_g3(
                proc,
                [b"not-a-valid-image", good],
                "describe <start_of_image> and <start_of_image>",
            )
        self.assertEqual(proc.mm_preprocess_cache.stats()["inflight"], 0)
        self.assertEqual(len(self._run_g3(proc, [good]).mm_items), 1)

    def test_inline_miss_path_skips_background_task_and_handles_errors_and_fallbacks(
        self,
    ):
        proc, cache = self._g3(), None
        cache = proc.mm_preprocess_cache
        r1, r2, r3 = (_png(112, 112, 700 + i) for i in (1, 2, 3))
        with _no_call(cache, "create_background_task"):
            self.assertEqual(len(self._run_g3(proc, [r1]).mm_items), 1)
        with (
            _no_call(cache, "create_background_task"),
            patch.object(
                proc, "prepare_artifact_batch", side_effect=RuntimeError("boom")
            ),
        ):
            with self.assertRaisesRegex(RuntimeError, "boom"):
                self._run_g3(proc, [r2])
        self.assertEqual(
            (cache.stats()["inflight"], len(self._run_g3(proc, [r2]).mm_items)), (0, 1)
        )
        orig_run = proc._run_preprocess_and_build_artifact_batch
        with (
            patch.object(
                cache, "create_background_task", wraps=cache.create_background_task
            ) as bg_spy,
            patch.object(
                proc, "_run_preprocess_and_build_artifact_batch", side_effect=orig_run
            ),
        ):
            self._run_g3(proc, [r3])
        self.assertEqual(bg_spy.call_count, 1)

    def test_hf_kwargs_and_replacement_memoization_and_fast_splice_guards(self):
        g4 = _build_gemma4(self, cache_mb=64, admission=ADMIT_ALL)
        g4_off = _build_gemma4(self, cache_mb=0, admission=ADMIT_ALL)
        kw = {
            "padding": False,
            "return_tensors": "pt",
            "images_kwargs": {"size": {"h": 8}},
        }
        merge = g4._merge_hf_processor_kwargs
        with patch.object(
            g4._processor, "_merge_kwargs", wraps=g4._processor._merge_kwargs
        ) as spy:
            i1, t1 = merge(g4._processor, g4._tokenizer, call_kwargs=kw)
            i1.setdefault("nested", {"a": 1})["a"], t1["x"] = 999, True
            i2, t2 = merge(g4._processor, g4._tokenizer, call_kwargs=kw)
            self.assertEqual(
                (spy.call_count, "nested" in i2, "x" in t2), (1, False, False)
            )
            g4._tokenizer.init_kwargs["_probe"] = 1
            merge(g4._processor, g4._tokenizer, call_kwargs=kw)
            merge(g4_off._processor, g4_off._tokenizer, call_kwargs=kw)
            self.assertEqual(spy.call_count, 2)

        img, prompt = _png(320, 240, 710), "describe <|image|> click"
        with _no_call(g4._processor, "get_text_with_replacements"):
            _assert_bit_exact(
                self,
                _run(_g4_call(g4, [img], prompt)),
                _run(_g4_call(g4_off, [img], prompt)),
            )

        g3 = self._g3()
        with patch.object(
            g3._processor,
            "get_text_with_replacements",
            wraps=g3._processor.get_text_with_replacements,
        ) as g3_spy:
            self._run_g3(g3, [_png(112, 112, 711)])
        self.assertEqual(g3_spy.call_count, 1)

        art = next(iter(g4.mm_preprocess_cache._entries.values())).value
        bo = SimpleNamespace(input_text=prompt, input_ids=None)
        for bad_kw in (
            {"truncation": True},
            {"max_length": 16},
            {"padding": "max_length"},
            {"pad_to_multiple_of": 8},
        ):
            self.assertIsNone(
                g4._try_splice_generic_input_ids(
                    processor=g4._processor,
                    tokenizer=g4._tokenizer,
                    base_output=bo,
                    mm_tokens=g4.mm_tokens,
                    artifacts=[art],
                    text_kwargs=bad_kw,
                )
            )

    def test_unaudited_and_custom_processors_keep_cache_disabled(self):
        for cls in (
            embedding_gemma2.EmbeddingGemma2SGLangProcessor,
            gemma3n.Gemma3nSGLangProcessor,
            nemotron35_reranker.Nemotron35RerankerProcessor,
            mlama.MllamaImageProcessor,
            whisper.WhisperProcessor,
            llava.LlavaImageProcessor,
        ):
            with self.subTest(cls=cls.__name__):
                self.assertFalse(cls.uses_preprocess_cache)
                self.assertFalse(cls.generic_image_preprocess_cache)


if __name__ == "__main__":
    unittest.main()
