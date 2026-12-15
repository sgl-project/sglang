"""Record SGLang's Python CPU path for Inkling 2 images as
`tests/fixtures/mm_parity/inkling-2-mini.json`.

The reference is `Inkling2MultimodalProcessor`: it takes the rendered ids and
decodes each image's bytes with PIL, without the EXIF orientation, puts an image
with transparency data over a checkerboard, then cuts unresized 40-pixel cells.
Rust resolves the spec from the checkpoint files in
`tests/fixtures/mm_parity/inkling-2-mini/`, a copy cut to the entries it reads;
each case records the spec SGLang's Rust MM gate resolves:

    python tests/scripts/generate_mm_inkling2_parity.py \
        thinkingmachines/Inkling-2-Mini --revision <sha>
"""

import argparse
import asyncio
import json
from pathlib import Path
from types import SimpleNamespace

from generate_mm_dsv41_parity import BUDGET
from generate_mm_llama4_parity import SHAPES
from generate_mm_parity import (
    CORPUS,
    FIXTURES,
    KNOWN_GAPS,
    PROCESSOR_FILES,
    encode,
    gate_spec,
    gradient,
    mm_server_args,
    publish_server_args,
    record_cases,
    rope1d_record,
    spec_json,
)
from huggingface_hub import HfApi, constants, snapshot_download
from PIL import Image

from sglang.test.test_utils import maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt.hf_transformers.config import get_config  # noqa: E402
from sglang.srt.hf_transformers.processor import get_processor  # noqa: E402
from sglang.srt.multimodal.processors.inkling2 import (  # noqa: E402
    Inkling2MultimodalProcessor,
)
from sglang.srt.parser.inkling_tokenizer import (  # noqa: E402
    CONTENT_IMAGE,
    IMAGE_TOKEN_ID,
)
from sglang.srt.rust_server.multimodal import RustMmModelDirSpec  # noqa: E402


def color_key_png(mode, seed):
    """An 8-bit PNG whose tRNS key is its first pixel's value."""
    image = Image.fromarray(gradient(48, 40, seed)).convert(mode)
    return encode(image, "PNG", transparency=image.getpixel((0, 0)))


def jpeg_cut(cut):
    """A JPEG without its last `cut` bytes; `_decode_rgb` appends the missing EOI."""
    data = encode(Image.fromarray(gradient(96, 64, 27)), "JPEG", quality=90)
    return data[:-cut]


# Decode paths CORPUS lacks: a tRNS key on L and RGB, a whole grid of cells, a
# JPEG with no EOI marker, one cut inside its scan, and a PNG cut short.
EXTRA = {
    "gray_trns_48x40.png": lambda: color_key_png("L", 25),
    "rgb_trns_48x40.png": lambda: color_key_png("RGB", 26),
    "cells_120x80.png": lambda: encode(Image.fromarray(gradient(120, 80, 28)), "PNG"),
    "no_eoi_96x64.jpg": lambda: jpeg_cut(2),
    "truncated_96x64.jpg": lambda: jpeg_cut(1200),
    "truncated_96x80.png": lambda: CORPUS["rgb_96x80.png"]()[:7000],
}
# `_decode_rgb` appends the EOI that PIL needs, and PIL decodes a scan cut short.
KNOWN_GAPS.update(
    {
        "no_eoi_96x64.jpg": "dynamo-multimodal's Inkling 2 decode refuses a JPEG "
        "without EOI; it must append the marker as SGLang does",
        "truncated_96x64.jpg": "dynamo-multimodal's Inkling 2 decode refuses a JPEG "
        "without EOI and a scan cut short; it must append the marker and keep "
        "libjpeg-turbo's output past its warning, as PIL does",
    }
)
# An 8-bit gray image with alpha (mode LA), written by generate_mm_kimi_k25_parity.py.
GRAY_ALPHA = "gray_alpha_64x48.png"


def cases():
    """(name, images, placeholders) per case."""
    for name in (*CORPUS, GRAY_ALPHA, *SHAPES, *BUDGET, *EXTRA):
        yield name, [name], 1
    yield "two images", ["rgb_96x80.png", "rgb_333x251.jpg"], 2
    yield "two placeholders, one image", ["rgb_96x80.png"], 2


class PythonPath:
    """SGLang's Inkling 2 processor over one checkpoint, on the CPU."""

    def __init__(self, model_dir):
        server_args = mm_server_args(revision=None)
        # The CPU has no Mamba state snapshots, which the default radix cache needs.
        publish_server_args(model_dir, device="cpu", disable_radix_cache=True)
        self.hf_config = get_config(str(model_dir), trust_remote_code=False)
        self.hf_processor = get_processor(str(model_dir))
        self.tokenizer = self.hf_processor.tokenizer
        self.processor = Inkling2MultimodalProcessor(
            self.hf_config, server_args, self.hf_processor, None, skip_mm_pool=True
        )
        spec = gate_spec(
            hf_config=self.hf_config,
            processor=self.hf_processor,
            server_args=server_args,
            model_path=str(model_dir),
        )
        assert isinstance(spec, RustMmModelDirSpec), spec
        self.spec = spec_json(spec)

    def prompt(self, num_images):
        """One `<|content_image|>` and placeholder per image, then text."""
        image = [self.tokenizer.convert_tokens_to_ids(CONTENT_IMAGE), IMAGE_TOKEN_ID]
        return image * num_images + self.tokenizer.encode(
            "Describe.", add_special_tokens=False
        )

    def run(self, input_ids, images):
        output = asyncio.run(
            self.processor.process_mm_data_async(
                image_data=images,
                request_obj=SimpleNamespace(input_ids=input_ids, video_data=None),
            )
        )
        return rope1d_record(output, dtypes=True)


def write_checkpoint(model_dir, out):
    """The files `spec_from_model_dir` reads, cut to the entries it reads."""
    config = json.loads((model_dir / "config.json").read_text())
    tokenizer_config = json.loads((model_dir / "tokenizer_config.json").read_text())
    tokenizer = json.loads((model_dir / "tokenizer.json").read_text())
    processor = json.loads((model_dir / "processor_config.json").read_text())
    named = set(tokenizer_config["extra_special_tokens"].values()) | {
        tokenizer_config["eos_token"],
        tokenizer_config["pad_token"],
        processor["image_token"],
    }
    added_tokens = [
        token for token in tokenizer["added_tokens"] if token["content"] in named
    ]
    # tokenizers numbers an added token that the vocabulary lacks after the
    # vocabulary, so the cut vocabulary holds each kept token at its own id.
    vocab = {token["content"]: token["id"] for token in added_tokens}
    files = {
        "config.json": {
            "model_type": config["model_type"],
            "text_config": {
                key: config["text_config"][key]
                for key in ("model_type", "hidden_size", "vocab_size")
            },
            "vision_config": {
                key: config["vision_config"][key]
                for key in (
                    "model_type",
                    "text_hidden_size",
                    "native_patch_size",
                    "adapter_merge_size",
                )
            },
        },
        "processor_config.json": processor,
        "tokenizer_config.json": {
            **{
                key: tokenizer_config[key]
                for key in (
                    "tokenizer_class",
                    "extra_special_tokens",
                    "eos_token",
                    "pad_token",
                )
            },
            "added_tokens_decoder": {
                token_id: token
                for token_id, token in tokenizer_config["added_tokens_decoder"].items()
                if token["content"] in named
            },
        },
        "tokenizer.json": {
            **{key: value for key, value in tokenizer.items() if key != "model"},
            "added_tokens": added_tokens,
            "model": {**tokenizer["model"], "vocab": vocab, "merges": []},
        },
    }
    out.mkdir(exist_ok=True)
    for name, document in files.items():
        (out / name).write_text(json.dumps(document, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model")
    parser.add_argument("--revision")
    args = parser.parse_args()
    revision = args.revision or HfApi().model_info(args.model).sha
    # Offline, huggingface_hub still lists the repo tree of a commit unless told not to.
    model_dir = Path(
        snapshot_download(
            args.model,
            revision=revision,
            allow_patterns=PROCESSOR_FILES,
            local_files_only=constants.HF_HUB_OFFLINE,
        )
    )
    name = args.model.split("/")[-1].lower()
    write_checkpoint(model_dir, FIXTURES / name)
    record_cases(
        model=args.model,
        revision=revision,
        cases=(
            (case, images, placeholders, {}) for case, images, placeholders in cases()
        ),
        make_path=lambda _config: PythonPath(model_dir),
        extra={**SHAPES, **BUDGET, **EXTRA},
        model_dir=name,
    )


if __name__ == "__main__":
    main()
