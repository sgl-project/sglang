import asyncio
import base64
import io
import re
from contextlib import ExitStack, contextmanager
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from PIL import ExifTags, Image
from transformers.feature_extraction_utils import BatchFeature

from sglang.srt.managers.req_types import MultimodalProcessorOutput
from sglang.srt.multimodal.cache import snapshot_media
from sglang.srt.multimodal.inkling2.image_processing import Inkling2ImageProcessor
from sglang.srt.multimodal.inkling2.processor import Inkling2MultimodalProcessor
from sglang.srt.multimodal.media_artifacts import TensorMediaArtifact
from sglang.srt.multimodal.media_io import ImageData
from sglang.srt.multimodal.processors.deepseek_v41 import DeepseekV41ImageProcessor
from sglang.srt.multimodal.processors.glm4v import Glm4vImageProcessor
from sglang.srt.multimodal.processors.minimax_m3_vl import MiniMaxM3VLProcessor
from sglang.srt.parser.inkling_tokenizer import IMAGE_TOKEN_ID as INKLING_IMAGE_TOKEN_ID
from sglang.srt.runtime_context import publish, reset_context
from sglang.srt.server_args import ServerArgs
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


def _png_data_url(
    width: int, height: int, color: tuple[int, ...], mode: str = "RGB"
) -> str:
    buf = io.BytesIO()
    Image.new(mode, (width, height), color).save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


class _StubTokenizer:
    def __init__(
        self,
        special_map: dict[str, int],
        *,
        bos_token: str | None = None,
        bos_token_id: int | None = None,
    ):
        self._special = dict(special_map)
        self.bos_token = bos_token
        self.bos_token_id = bos_token_id
        if bos_token is not None and bos_token_id is not None:
            self._special[bos_token] = bos_token_id
        self._id_to_tok = {v: k for k, v in self._special.items()}
        self.all_special_tokens = list(self._special.keys())
        self.additional_special_tokens = list(self._special.keys())

    def convert_tokens_to_ids(self, token):
        if isinstance(token, list):
            return [self._special.get(t) for t in token]
        return self._special.get(token)

    def convert_ids_to_tokens(self, token_id):
        return self._id_to_tok.get(token_id, "<unk>")

    def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
        ids: list[int] = []
        if add_special_tokens and self.bos_token_id is not None:
            ids.append(self.bos_token_id)
        i = 0
        while i < len(text):
            matched = next(
                (
                    (tok, tid)
                    for tok, tid in self._special.items()
                    if text.startswith(tok, i)
                ),
                None,
            )
            if matched is not None:
                ids.append(matched[1])
                i += len(matched[0])
            else:
                ids.append(ord(text[i]) % 90 + 10)
                i += 1
        return ids

    def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
        return "".join(self._id_to_tok.get(i, "x") for i in ids)

    def __call__(self, text, return_tensors=None, add_special_tokens=True, **kwargs):
        ids = self.encode(text, add_special_tokens=add_special_tokens)
        if return_tensors == "pt":
            return {"input_ids": torch.tensor([ids], dtype=torch.long)}
        return {"input_ids": ids}


class _StubImageProcessor:
    def __init__(self, patch_size: int = 14, merge_size: int = 2):
        self.patch_size = patch_size
        self.merge_size = merge_size

    def __call__(self, images, return_tensors="pt", **kwargs):
        if not isinstance(images, list):
            images = [images]
        grids, chunks = [], []
        for img in images:
            w, h = img.size
            gh = max(
                self.merge_size,
                (h // self.patch_size) // self.merge_size * self.merge_size,
            )
            gw = max(
                self.merge_size,
                (w // self.patch_size) // self.merge_size * self.merge_size,
            )
            grids.append([1, gh, gw])
            chunks.append(torch.full((gh * gw, 4), float(w + h), dtype=torch.float32))
        return {
            "pixel_values": torch.cat(chunks, dim=0),
            "image_grid_thw": torch.tensor(grids, dtype=torch.long),
        }


class _StubHfProcessor:
    def __init__(
        self,
        tokenizer: _StubTokenizer,
        image_processor: _StubImageProcessor,
        image_token: str,
        image_start_token: str = "",
        image_end_token: str = "",
    ):
        self.tokenizer = tokenizer
        self.image_processor = image_processor
        self.video_processor = None
        self.image_token = image_token
        self.image_start_token = image_start_token
        self.image_end_token = image_end_token

    def __call__(
        self,
        text=None,
        images=None,
        return_tensors="pt",
        add_special_tokens=True,
        **kwargs,
    ):
        out: dict = {}
        if images:
            out.update(
                self.image_processor(images=images, return_tensors=return_tensors)
            )
        if text is not None:
            prompt = text[0] if isinstance(text, list) else text
            if images and "image_grid_thw" in out:
                merge_area = self.image_processor.merge_size**2
                expanded_iter = iter(
                    f"{self.image_start_token}"
                    f"{self.image_token * ((g[0] * g[1] * g[2]) // merge_area)}"
                    f"{self.image_end_token}"
                    for g in out["image_grid_thw"].tolist()
                )
                prompt = re.sub(
                    re.escape(self.image_token),
                    lambda _: next(expanded_iter),
                    prompt,
                )
            out["input_ids"] = self.tokenizer(
                prompt,
                return_tensors=return_tensors,
                add_special_tokens=add_special_tokens,
            )["input_ids"]
        return BatchFeature(out)


class _DummyConfig(SimpleNamespace):
    def to_dict(self):
        return {
            k: v.to_dict() if hasattr(v, "to_dict") else v
            for k, v in self.__dict__.items()
        }


def _run_model(
    proc,
    model: str,
    images: list,
    *,
    prefix: str = "hi ",
    placeholders: int | None = None,
) -> MultimodalProcessorOutput:
    n = len(images) if placeholders is None else placeholders
    if model == "m3":
        coro = proc.process_mm_data_async(
            image_data=images,
            audio_data=None,
            input_text=prefix + " ".join("]<]image[>[" for _ in range(n)),
            request_obj=SimpleNamespace(video_data=None, audio_data=None),
        )
    elif model == "glm4v":
        coro = proc.process_mm_data_async(
            image_data=images,
            input_text=prefix + " ".join("<|image|>" for _ in range(n)),
            request_obj=SimpleNamespace(video_data=None, audio_data=None),
        )
    elif model == "inkling2":
        ids = [11] + [tok for _ in range(n) for tok in (INKLING_IMAGE_TOKEN_ID, 22)]
        coro = proc.process_mm_data_async(
            image_data=images,
            request_obj=SimpleNamespace(input_ids=ids, video_data=None),
        )
    elif model == "dsv41":
        ids = [10] + [tok for _ in range(n) for tok in (3001, 20)]
        coro = proc.process_mm_data_async(
            image_data=images,
            input_text=ids,
            request_obj=SimpleNamespace(),
        )
    else:
        raise ValueError(f"Unknown model: {model}")
    out = asyncio.run(coro)
    proc.finalize_cache_identities(out)
    for item in out.mm_items:
        item.set_pad_value()
    return out


@contextmanager
def _make_model(
    model: str,
    *,
    cache_mb: int,
    mm_process_config=None,
    bos_token: str | None = None,
    bos_token_id: int | None = None,
):
    reset_context()
    server_args = ServerArgs(
        model_path="dummy",
        dtype="bfloat16",
        mm_preprocessing_device="cpu",
        mm_preprocess_cache_size_mb=cache_mb,
        image_processor_backend="pil",
        mm_process_config=mm_process_config or {},
    )
    publish(server_args, role="test")
    proc = None
    with ExitStack() as stack:
        try:
            if model == "m3":
                stack.enter_context(
                    patch(
                        "sglang.srt.multimodal.processors.minimax_m3_vl.model_config_of",
                        return_value=SimpleNamespace(dtype=torch.bfloat16),
                    )
                )
                tok = _StubTokenizer(
                    {
                        "]<]image[>[": 1001,
                        "]<]start of image[>[": 1002,
                        "]<]end of image[>[": 1003,
                        "]<]video[>[": 1004,
                    },
                    bos_token=bos_token,
                    bos_token_id=bos_token_id,
                )
                hf_proc = _StubHfProcessor(
                    tok,
                    _StubImageProcessor(patch_size=14, merge_size=2),
                    "]<]image[>[",
                    image_start_token="]<]start of image[>[",
                    image_end_token="]<]end of image[>[",
                )
                hf_cfg = _DummyConfig(
                    model_type="minimax_m3_vl",
                    architectures=["MiniMaxM3SparseForConditionalGeneration"],
                    image_token_id=1001,
                    video_token_id=1004,
                )
                proc = MiniMaxM3VLProcessor(hf_cfg, server_args, hf_proc, "default")
                proc.bind_model_dtype(torch.bfloat16)
            elif model == "glm4v":
                tok = _StubTokenizer(
                    {
                        "<|image|>": 2001,
                        "<|video|>": 2002,
                        "<|begin_of_image|>": 2003,
                        "<|end_of_image|>": 2004,
                        "<|begin_of_video|>": 2005,
                        "<|end_of_video|>": 2006,
                    },
                    bos_token=bos_token,
                    bos_token_id=bos_token_id,
                )
                hf_proc = _StubHfProcessor(
                    tok, _StubImageProcessor(patch_size=14, merge_size=2), "<|image|>"
                )
                hf_cfg = _DummyConfig(
                    model_type="glm4v",
                    architectures=["Glm4vForConditionalGeneration"],
                    image_token_id=2001,
                    video_token_id=2002,
                    image_start_token_id=2003,
                    image_end_token_id=2004,
                    video_start_token_id=2005,
                    video_end_token_id=2006,
                    vision_config=_DummyConfig(spatial_merge_size=2),
                    text_config=_DummyConfig(
                        rope_scaling={"mrope_section": [8, 12, 12]},
                        rope_parameters=None,
                    ),
                )
                proc = Glm4vImageProcessor(hf_cfg, server_args, hf_proc, "default")
                proc.bind_model_dtype(torch.bfloat16)
            elif model == "inkling2":
                tok = _StubTokenizer({"<img/>": INKLING_IMAGE_TOKEN_ID})
                hf_proc = SimpleNamespace(
                    tokenizer=tok, image_processor=Inkling2ImageProcessor()
                )
                hf_cfg = _DummyConfig(
                    model_type="inkling2",
                    architectures=["Inkling2ForConditionalGeneration"],
                    vision_config=_DummyConfig(patch_size=40),
                )
                proc = Inkling2MultimodalProcessor(
                    hf_cfg, server_args, hf_proc, "default"
                )
            elif model == "dsv41":
                tok = _StubTokenizer({"<image>": 3001})
                hf_cfg = _DummyConfig(
                    model_type="deepseek_v4",
                    architectures=["DeepseekV4ForCausalLM"],
                    image_token_id=3001,
                    vision_patch_size=14,
                    vision_max_wh_ratio=None,
                    vision_min_pixels=0,
                    vision_downsample_ratio=3,
                    vision_max_n_token=256,
                )
                proc = DeepseekV41ImageProcessor(hf_cfg, server_args, tok, "default")
            else:
                raise ValueError(f"Unknown model: {model}")
            yield proc, lambda imgs, **kw: _run_model(proc, model, imgs, **kw)
        finally:
            if proc is not None:
                proc.shutdown()
            reset_context()


def _assert_outputs_equal(
    expected: MultimodalProcessorOutput, actual: MultimodalProcessorOutput
) -> None:
    assert expected.input_ids == actual.input_ids
    assert len(expected.mm_items) == len(actual.mm_items)
    for exp_item, act_item in zip(expected.mm_items, actual.mm_items):
        assert exp_item.offsets == act_item.offsets
        torch.testing.assert_close(exp_item.feature, act_item.feature, rtol=0, atol=0)
        assert exp_item.identity == act_item.identity
        assert exp_item.hash == act_item.hash
        assert exp_item.pad_values == act_item.pad_values
        torch.testing.assert_close(
            exp_item.model_specific_data, act_item.model_specific_data, rtol=0, atol=0
        )
    torch.testing.assert_close(
        expected.mrope_positions, actual.mrope_positions, rtol=0, atol=0
    )
    torch.testing.assert_close(
        expected.mrope_position_delta, actual.mrope_position_delta, rtol=0, atol=0
    )
    assert MultimodalProcessorOutput.build_padded_input_ids(
        expected.input_ids, expected.mm_items
    ) == MultimodalProcessorOutput.build_padded_input_ids(
        actual.input_ids, actual.mm_items
    )


@pytest.mark.parametrize("model", ["m3", "glm4v", "inkling2", "dsv41"])
def test_cache_off_on_full_parity(model: str):
    img_a = _png_data_url(84, 42, (20, 80, 180))
    img_b = _png_data_url(42, 42, (180, 40, 20))
    mm_cfg = {"video": {"fps": 2}} if model == "m3" else None

    with _make_model(model, cache_mb=0, mm_process_config=mm_cfg) as (_, run_off):
        off_single = run_off([ImageData(url=img_a)])
        off_pair = run_off([ImageData(url=img_a), ImageData(url=img_b)])

    with _make_model(model, cache_mb=64, mm_process_config=mm_cfg) as (cached, run_on):
        cache = cached.mm_preprocess_cache
        cold = run_on([ImageData(url=img_a)])
        assert cache.hits == 0

        hit = run_on([ImageData(url=img_a)])
        assert cache.hits == 1

        partial = run_on([ImageData(url=img_a), ImageData(url=img_b)])
        assert cache.hits == 2

    _assert_outputs_equal(off_single, cold)
    _assert_outputs_equal(off_single, hit)
    _assert_outputs_equal(off_pair, partial)


@pytest.mark.parametrize("model", ["m3", "glm4v", "inkling2", "dsv41"])
def test_placeholder_mismatch_fails_before_caching(model: str):
    img = _png_data_url(84, 42, (20, 80, 180))
    with _make_model(model, cache_mb=64) as (proc, run):
        with pytest.raises(ValueError):
            run([ImageData(url=img)], placeholders=0)
        assert len(proc.mm_preprocess_cache) == 0


def test_m3_max_long_side_pixel_isolates_cache_keys():
    img = _png_data_url(560, 280, (255, 0, 0))
    with _make_model("m3", cache_mb=64) as (proc, run):
        out_default = run([ImageData(url=img)])
        out_small = run([ImageData(url=img, max_long_side_pixel=280)])
        assert proc.mm_preprocess_cache.hits == 0
        assert len(proc.mm_preprocess_cache) == 2
        assert out_default.input_ids != out_small.input_ids
        assert out_default.mm_items[0].identity != out_small.mm_items[0].identity


def test_inkling2_rgba_checkerboard_parity():
    img_rgba = _png_data_url(80, 40, (200, 100, 50, 128), mode="RGBA")
    with _make_model("inkling2", cache_mb=0) as (_, run_off):
        off_out = run_off([ImageData(url=img_rgba)])
    with _make_model("inkling2", cache_mb=64) as (cached, run_on):
        cold = run_on([ImageData(url=img_rgba)])
        hit = run_on([ImageData(url=img_rgba)])
        assert cached.mm_preprocess_cache.hits == 1
    _assert_outputs_equal(off_out, cold)
    _assert_outputs_equal(off_out, hit)


def test_pil_exif_orientation_serialized_and_in_memory():
    img_normal = Image.new("RGB", (168, 84), (30, 90, 150))
    img_in_mem = Image.new("RGB", (168, 84), (30, 90, 150))
    img_in_mem.getexif()[ExifTags.Base.Orientation] = 6
    assert (
        snapshot_media(img_normal).content_digest
        != snapshot_media(img_in_mem).content_digest
    )

    with _make_model("glm4v", cache_mb=0) as (_, run_off):
        off_rotated = run_off([img_in_mem])
    with _make_model("glm4v", cache_mb=64) as (proc, run_on):
        out_normal = run_on([img_normal])
        out_rotated = run_on([img_in_mem])
        assert proc.mm_preprocess_cache.hits == 0
        assert not torch.equal(
            out_normal.mm_items[0].model_specific_data["image_grid_thw"],
            out_rotated.mm_items[0].model_specific_data["image_grid_thw"],
        )
    _assert_outputs_equal(off_rotated, out_rotated)


@pytest.mark.parametrize("model", ["m3", "glm4v"])
def test_auto_bos_tokenization_matches_uncached(model: str):
    img = _png_data_url(84, 42, (20, 80, 180))
    kwargs = {"bos_token": "<bos>", "bos_token_id": 1}
    with _make_model(model, cache_mb=0, **kwargs) as (_, run_off):
        off_plain = run_off([ImageData(url=img)], prefix="hi ")
        off_bos = run_off([ImageData(url=img)], prefix="<bos>hi ")
    with _make_model(model, cache_mb=64, **kwargs) as (_, run_on):
        on_plain = run_on([ImageData(url=img)], prefix="hi ")
        on_bos = run_on([ImageData(url=img)], prefix="<bos>hi ")
    _assert_outputs_equal(off_plain, on_plain)
    _assert_outputs_equal(off_bos, on_bos)


def test_skip_compute_hash_keeps_distinct_request_identities(monkeypatch):
    monkeypatch.setenv("SGLANG_MM_SKIP_COMPUTE_HASH", "1")
    img = _png_data_url(84, 42, (20, 80, 180))
    with _make_model("glm4v", cache_mb=64) as (proc, run):
        out1 = run([ImageData(url=img)])
        out2 = run([ImageData(url=img)])
        assert proc.mm_preprocess_cache.hits == 1
        assert out1.mm_items[0].identity != out2.mm_items[0].identity


def test_is_preprocessed_input_inherits_base_format_check():
    precomputed = {"format": "precomputed_embedding", "feature": torch.zeros(1, 4)}
    processor_out = {"format": "processor_output", "pixel_values": torch.zeros(1, 4)}
    raw_url = {"url": "https://example.com/a.png"}
    for cls in (MiniMaxM3VLProcessor, Glm4vImageProcessor, DeepseekV41ImageProcessor):
        assert cls._is_preprocessed_input(precomputed)
        assert cls._is_preprocessed_input(processor_out)
        assert not cls._is_preprocessed_input(raw_url)
        assert not cls._is_preprocessed_input(ImageData(url="a.png"))


def test_tensor_media_artifact_cache_value_and_size_items():
    cpu_tensor = torch.ones((4, 4), dtype=torch.bfloat16)
    artifact = TensorMediaArtifact(
        content_digest="sha256:" + "0" * 64,
        artifact_key="sha256:" + "1" * 64,
        feature_hash=123,
        feature=cpu_tensor,
        model_specific_data={"image_grid_thw": torch.tensor([[1, 2, 2]])},
        num_tokens=4,
    )
    assert artifact.has_feature
    assert artifact.cache_value() is artifact
    assert any(item is cpu_tensor for item in artifact.cache_size_items())


def test_glm4v_cache_miss_retries_on_cpu_after_gpu_oom(monkeypatch):
    from transformers.image_processing_utils import BaseImageProcessor

    img = _png_data_url(84, 42, (20, 80, 180))
    with _make_model("glm4v", cache_mb=64) as (proc, run):
        monkeypatch.setattr(proc, "disable_fast_image_processor", False)
        monkeypatch.setattr(proc, "_fast_image_processor_device", lambda _p: "cuda:0")
        orig_ip = proc._processor.image_processor
        calls: list[str] = []

        class _FlakyIP(BaseImageProcessor):
            def __call__(self, *args, **kwargs):
                dev = str(kwargs.get("device", "cpu"))
                calls.append(dev)
                if dev.startswith("cuda"):
                    raise torch.cuda.OutOfMemoryError("simulated OOM")
                kwargs.pop("device", None)
                return orig_ip(*args, **kwargs)

        monkeypatch.setattr(proc._processor, "image_processor", _FlakyIP())
        cold = run([ImageData(url=img)])
        assert calls == ["cuda:0", "cpu"]
        hit = run([ImageData(url=img)])
        assert proc.mm_preprocess_cache.hits == 1
        assert calls == ["cuda:0", "cpu"]
        _assert_outputs_equal(cold, hit)
