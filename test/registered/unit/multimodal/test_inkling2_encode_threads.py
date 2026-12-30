"""Inkling-2 image preprocessing: --mm-image-encode-threads (default auto).

The images of one request are encoded on a pool. The pool path must produce exactly
the tensors of the sequential path, in the same order."""

import argparse
import io
import os
import sys
import threading
import types

import numpy as np
import pytest
import torch
from PIL import Image, UnidentifiedImageError

from sglang.srt.arg_groups.fields.mm import Mm
from sglang.srt.multimodal.inkling2 import (
    Inkling2ImageProcessor,
    image_processing,
)
from sglang.srt.multimodal.inkling2 import processor as processor_module
from sglang.srt.multimodal.inkling2.processor import Inkling2MultimodalProcessor
from sglang.srt.parser.inkling_tokenizer import IMAGE_TOKEN_ID
from sglang.srt.server_args import ServerArgs
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=30, suite="base-a-test-cpu")


def _jpeg(seed, size=(768, 432)):
    pixels = np.random.RandomState(seed).randint(
        0, 256, (size[1], size[0], 3), dtype=np.uint8
    )
    stream = io.BytesIO()
    Image.fromarray(pixels).save(stream, format="JPEG", quality=90)
    return stream.getvalue()


@pytest.fixture(scope="module")
def images():
    return [_jpeg(seed) for seed in range(6)]


def _assert_same(a, b):
    assert set(a.keys()) == set(b.keys())
    for key in a.keys():
        if isinstance(a[key], torch.Tensor):
            assert a[key].dtype == b[key].dtype and a[key].shape == b[key].shape, key
            assert torch.equal(a[key], b[key]), key
        else:
            assert a[key] == b[key], key


def test_default_is_auto_and_the_flag_overrides_it():
    assert Mm().mm_image_encode_threads is None
    parser = argparse.ArgumentParser(add_help=False)
    ServerArgs.add_cli_args(parser)
    model = ["--model-path", "dummy"]
    assert parser.parse_args(model).mm_image_encode_threads is None
    flag = ["--mm-image-encode-threads", "1"]
    assert parser.parse_args(model + flag).mm_image_encode_threads == 1


@pytest.mark.parametrize(
    "requested, workers, expected",
    [
        (None, 1, 8),  # auto, one tokenizer worker
        (None, 4, 1),  # auto, the workers already encode requests in parallel
        (8, 4, 8),  # an explicit value wins over the worker count
        (0, 1, 0),  # explicit off
        (3, 1, 3),
    ],
)
def test_auto_thread_count_follows_the_tokenizer_workers(requested, workers, expected):
    assert processor_module.resolve_encode_threads(requested, workers) == expected


@pytest.mark.parametrize("threads", [2, 4, 8, 64])
def test_pool_output_is_bit_identical(images, threads):
    processor = Inkling2ImageProcessor()
    sequential = processor.preprocess(images)
    assert sequential["vision_patches_bthwc"].shape == (6 * 220, 2, 40, 40, 3)
    _assert_same(sequential, processor.preprocess(images, encode_threads=threads))


def test_pool_keeps_image_order(images):
    processor = Inkling2ImageProcessor()
    expected = [
        processor.preprocess([image])["vision_patches_bthwc"] for image in images
    ]
    pooled = processor.preprocess(images, encode_threads=4)["vision_patches_bthwc"]
    for index, patches in enumerate(expected):
        assert torch.equal(pooled[index * 220 : (index + 1) * 220], patches)


@pytest.mark.parametrize("threads", [0, 1])
def test_one_thread_or_zero_does_not_touch_the_pool(images, monkeypatch, threads):
    def no_pool(_):
        raise AssertionError("the sequential path must not create the pool")

    monkeypatch.setattr(image_processing, "_encode_pool", no_pool)
    processor = Inkling2ImageProcessor()
    _assert_same(
        processor.preprocess(images[:3]),
        processor.preprocess(images[:3], encode_threads=threads),
    )


def test_single_image_does_not_touch_the_pool(images, monkeypatch):
    def no_pool(_):
        raise AssertionError("one image gains nothing from the pool")

    monkeypatch.setattr(image_processing, "_encode_pool", no_pool)
    Inkling2ImageProcessor().preprocess(images[:1], encode_threads=8)


def _record_threads(monkeypatch):
    names = []
    original = Inkling2ImageProcessor._encode

    def recording(self, *args, **kwargs):
        names.append(threading.current_thread().name)
        return original(self, *args, **kwargs)

    monkeypatch.setattr(Inkling2ImageProcessor, "_encode", recording)
    return names


def test_threads_above_one_run_the_encode_on_the_pool(images, monkeypatch):
    names = _record_threads(monkeypatch)
    Inkling2ImageProcessor().preprocess(images, encode_threads=4)
    assert len(names) == len(images)
    assert all(name.startswith("inkling2-enc") for name in names), names


def test_sequential_paths_run_the_encode_on_the_caller_thread(images, monkeypatch):
    names = _record_threads(monkeypatch)
    processor = Inkling2ImageProcessor()
    processor.preprocess(images[:3])
    processor.preprocess(images[:3], encode_threads=1)
    processor.preprocess(images[:1], encode_threads=8)
    assert names and all(name == threading.current_thread().name for name in names)


def test_changing_the_thread_count_replaces_the_pool(images, monkeypatch):
    monkeypatch.setattr(image_processing, "_host_cpus", lambda: 64)
    processor = Inkling2ImageProcessor()
    processor.preprocess(images[:2], encode_threads=2)
    small = image_processing._encode_pool(2)
    assert small._max_workers == 2
    processor.preprocess(images[:2], encode_threads=3)
    assert image_processing._encode_pool(3)._max_workers == 3


def test_worker_error_propagates(images):
    processor = Inkling2ImageProcessor()
    with pytest.raises(UnidentifiedImageError):
        processor.preprocess([images[0], b"not an image", images[1]], encode_threads=4)


def test_pool_is_capped_at_the_available_cpus(monkeypatch):
    monkeypatch.setattr(image_processing, "_host_cpus", lambda: 2)
    assert image_processing._encode_pool(8)._max_workers == 2


def test_host_cpus_uses_the_affinity_mask_when_there_is_one(monkeypatch):
    if hasattr(os, "sched_getaffinity"):
        monkeypatch.setattr(os, "sched_getaffinity", lambda pid: {0, 1, 2})
        assert image_processing._host_cpus() == 3
    monkeypatch.delattr(os, "sched_getaffinity", raising=False)
    monkeypatch.setattr(os, "cpu_count", lambda: None)
    assert image_processing._host_cpus() == 1


@pytest.mark.parametrize(
    "requested, workers, expected", [(5, 4, 5), (None, 1, 8), (None, 4, 1)]
)
def test_processor_init_resolves_the_server_argument(
    monkeypatch, requested, workers, expected
):
    monkeypatch.setattr(
        processor_module.BaseMultimodalProcessor,
        "__init__",
        lambda self, *args, **kwargs: None,
    )
    monkeypatch.setattr(
        processor_module,
        "get_mm",
        lambda: types.SimpleNamespace(mm_image_encode_threads=requested),
    )
    monkeypatch.setattr(
        processor_module,
        "get_serving",
        lambda: types.SimpleNamespace(tokenizer_worker_num=workers),
    )
    built = Inkling2MultimodalProcessor(
        types.SimpleNamespace(vision_config=object()),
        None,
        types.SimpleNamespace(image_processor=Inkling2ImageProcessor()),
    )
    assert built.image_encode_threads == expected


def test_assemble_items_match_with_the_pool(monkeypatch, images):
    monkeypatch.setattr(
        processor_module.BaseMultimodalProcessor,
        "__init__",
        lambda self, *args, **kwargs: None,
    )
    monkeypatch.setattr(
        processor_module,
        "get_mm",
        lambda: types.SimpleNamespace(mm_image_encode_threads=0),
    )
    monkeypatch.setattr(
        processor_module,
        "get_serving",
        lambda: types.SimpleNamespace(tokenizer_worker_num=1),
    )
    processor = Inkling2MultimodalProcessor(
        types.SimpleNamespace(vision_config=object()),
        None,
        types.SimpleNamespace(image_processor=Inkling2ImageProcessor()),
    )
    input_ids = [5, IMAGE_TOKEN_ID, 6, IMAGE_TOKEN_ID, IMAGE_TOKEN_ID, 7]
    # a processor built without a server encodes sequentially (class default 0)
    assert Inkling2MultimodalProcessor.image_encode_threads == 0
    # --mm-image-encode-threads 0 encodes sequentially
    assert processor.image_encode_threads == 0
    base = processor.assemble(list(input_ids), images[:3])
    processor.image_encode_threads = 8
    pooled = processor.assemble(list(input_ids), images[:3])
    assert pooled.input_ids == base.input_ids
    assert len(pooled.mm_items) == len(base.mm_items) == 3
    for a, b in zip(base.mm_items, pooled.mm_items):
        assert a.offsets == b.offsets
        assert a.hash == b.hash
        assert torch.equal(a.feature, b.feature)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v", "-s"]))
