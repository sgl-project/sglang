"""Record SGLang's Python CPU path for Kimi-K3 and Kimi-K3.1 images as
`tests/fixtures/mm_parity/<model>.json`.

The reference is `KimiK3ImageProcessor` on the CPU: PIL decode with no EXIF
orientation and the alpha kept, then the checkpoint's own `KimiK3Processor`
(PIL bicubic resize, the chessboard fill after the resize, zero pad, numpy
normalize). Each case records the `media_proc_cfg` values that processor reads
as Dynamo's `KimiK3Spec`; the `in_patch_limit` cases rewrite
`preprocessor_config.json` so that every format goes through the resize. The
Rust test encodes each image's size header with the server's tokenizer:

    python tests/scripts/generate_mm_kimi_k3_parity.py \
        moonshotai/Kimi-K3 --revision <sha>
    python tests/scripts/generate_mm_kimi_k3_parity.py \
        moonshotai/Kimi-K3.1-Pro --revision <sha> --server-args-from <Kimi-K3 dir>

It also writes `<model>/`, the checkpoint files Rust resolves the spec from.
"""

import argparse
import json
import struct
import tempfile
import zlib
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from generate_mm_parity import (
    CORPUS,
    FIXTURES,
    PROCESSOR_FILES,
    encode,
    gate_spec,
    gradient,
    mm_server_args,
    process,
    publish_server_args,
    record_cases,
    rope1d_record,
)
from huggingface_hub import HfApi, snapshot_download
from huggingface_hub.constants import HF_HUB_OFFLINE
from PIL import Image

from sglang.test.test_utils import maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt.hf_transformers.config import get_config  # noqa: E402
from sglang.srt.hf_transformers.processor import get_processor  # noqa: E402
from sglang.srt.multimodal.processors.kimi_k3 import (  # noqa: E402
    KimiK3ImageProcessor,
    _encode_k3_special_tokens,
)
from sglang.srt.rust_server.multimodal import RustMmModelDirSpec  # noqa: E402

# The checkpoint's processor is remote code with a tiktoken vocabulary.
CHECKPOINT_FILES = [*PROCESSOR_FILES, "tiktoken.model", "*.py"]
# The `media_proc_cfg` keys `KimiK3Spec` takes.
SPEC_KEYS = (
    "patch_size",
    "merge_kernel_size",
    "in_patch_limit",
    "patch_limit_on_one_side",
    "image_mean",
    "image_std",
    "transparent_bg_config",
    "transparent_bg_fill_stage",
    "fixed_output_tokens",
)


def gray_png(width, height, depth, seed, trns=None):
    """A grayscale PNG below 8 bits, which Pillow cannot write with a tRNS chunk."""

    def chunk(tag, data):
        crc = zlib.crc32(tag + data)
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)

    samples = np.random.default_rng(seed).integers(0, 1 << depth, (height, width))
    bits = np.unpackbits(samples.astype(np.uint8)[..., None], axis=-1)[..., -depth:]
    rows = np.packbits(bits.reshape(height, -1), axis=-1)
    raw = b"".join(b"\x00" + row.tobytes() for row in rows)
    header = struct.pack(">IIBBBBB", width, height, depth, 0, 0, 0, 0)
    extra = b"" if trns is None else chunk(b"tRNS", struct.pack(">H", trns))
    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", header)
        + extra
        + chunk(b"IDAT", zlib.compress(raw))
        + chunk(b"IEND", b"")
    )


def transparent_gif():
    image = Image.fromarray(gradient(56, 56, 18)).convert("P")
    image.paste(0, (12, 8, 44, 40))
    return encode(image, "GIF", transparency=0)


# Decode forms Pillow resizes in their native mode, which CORPUS lacks, and a
# truncated PNG that both sides refuse.
EXTRA = {
    "gray_trns_64x48.png": lambda: encode(
        Image.fromarray(gradient(64, 48, 23)[..., 0] // 16 * 16), "PNG", transparency=96
    ),
    "palette_64x48.png": lambda: encode(
        Image.fromarray(gradient(64, 48, 24)).convert("P"), "PNG"
    ),
    "bilevel_64x48.png": lambda: encode(
        Image.fromarray(gradient(64, 48, 25)[..., 0]).convert("1"), "PNG"
    ),
    "bilevel_trns_64x48.png": lambda: gray_png(64, 48, 1, 26, trns=1),
    "transparent_56x56.gif": transparent_gif,
    "truncated_96x80.png": lambda: CORPUS["rgb_96x80.png"]()[:7000],
}
# Images other generators wrote: an 8-bit gray image with alpha, one pixel, and
# a large image and both sides past the shipped 7168-pixel side.
SHARED = [
    "gray_alpha_64x48.png",
    "one_1x1.png",
    "large_1500x1200.png",
    "wide_43000x20.png",
    "tall_20x43000.png",
]
# A 4-patch budget resizes every image above 4 patches; one patch resizes the 40x30 PNGs.
SMALL = {"in_patch_limit": 4}
ONE_PATCH = {"in_patch_limit": 1}
RESIZED = [
    name
    for name in (*CORPUS, *EXTRA, "gray_alpha_64x48.png")
    if not name.endswith("_40x30.png")
    and name not in ("tiny_10x10.png", "truncated_96x80.png")
]
NATIVE_MODE = (
    "Dynamo refuses a palette, 1-bit, L with tRNS, 16-bit gray or CMYK source "
    "that needs a resize; Pillow resizes it in its native mode"
)
KNOWN_GAPS = dict.fromkeys(
    [
        *(
            f"{name} small"
            for name in (
                "cmyk_80x64.jpg",
                "palette_transparency_70x50.png",
                "animated_48x40.gif",
                "gray_trns_64x48.png",
                "palette_64x48.png",
                "bilevel_64x48.png",
                "bilevel_trns_64x48.png",
                "transparent_56x56.gif",
            )
        ),
        "gray16_40x30.png one patch",
        "gray16_trns_40x30.png one patch",
    ],
    NATIVE_MODE,
)


def cases():
    """(name, images, placeholders, media_proc_cfg overrides) per case."""
    for name in (*CORPUS, *EXTRA, *SHARED):
        yield name, [name], 1, None
    two = ["rgb_96x80.png", "rgba_80x60.png"]
    yield "two images", two, 2, None
    yield "two placeholders, one image", ["rgb_96x80.png"], 2, None
    for name in RESIZED:
        yield f"{name} small", [name], 1, SMALL
    for name in CORPUS:
        if name.endswith("_40x30.png"):
            yield f"{name} one patch", [name], 1, ONE_PATCH
    yield "two images small", two, 2, SMALL


def checkpoint(model_dir, overrides, scratch):
    """`model_dir`, or a copy whose `media_proc_cfg` takes `overrides`."""
    if not overrides:
        return model_dir
    copy = Path(scratch) / "_".join(
        f"{key}_{value}" for key, value in overrides.items()
    )
    copy.mkdir()
    for path in model_dir.iterdir():
        if path.name != "preprocessor_config.json":
            (copy / path.name).symlink_to(path.resolve())
    config = json.loads((model_dir / "preprocessor_config.json").read_text())
    config["media_proc_cfg"].update(overrides)
    (copy / "preprocessor_config.json").write_text(json.dumps(config))
    return copy


class PythonPath:
    """SGLang's Kimi-K3 processor over one checkpoint directory."""

    def __init__(self, model_dir, server_args_from):
        server_args = mm_server_args()
        publish_server_args(
            server_args_from or model_dir,
            trust_remote_code=True,
            # Scheduler settings a CPU host needs to resolve this model's args.
            device="cpu",
            mamba_radix_cache_strategy="no_buffer",
            disable_overlap_schedule=True,
            mm_preprocess_cache_size_mb=0,
        )
        self.hf_config = get_config(str(model_dir), trust_remote_code=True)
        self.hf_processor = get_processor(str(model_dir), trust_remote_code=True)
        # PIL decode, which a classmethod reads from the class.
        KimiK3ImageProcessor.gpu_image_decode = False
        self.processor = KimiK3ImageProcessor(
            self.hf_config, server_args, self.hf_processor, None, skip_mm_pool=True
        )
        assert not self.processor.mm_preprocess_cache.enabled
        # SGLang's Rust MM gate serves this checkpoint as a model-dir family.
        spec = gate_spec(
            hf_config=self.hf_config,
            processor=self.hf_processor,
            server_args=SimpleNamespace(revision=None),
            model_path=str(model_dir),
        )
        assert isinstance(spec, RustMmModelDirSpec), spec
        assert spec.family == "kimi_k3", spec
        cfg = self.hf_processor.media_processor.media_proc_cfg
        self.spec = {
            "family": "kimi_k3",
            "image_token_id": self.hf_config.media_placeholder_token_id,
            **{key: cfg[key] for key in SPEC_KEYS},
        }

    def prompt(self, num_images):
        """Text, then one `<|media_pad|>` per image as the chat template emits it, then text."""
        return _encode_k3_special_tokens(
            self.hf_processor.tokenizer,
            "Look: " + "<|media_pad|>" * num_images + "Describe.",
        )

    def run(self, input_ids, images):
        output = process(processor=self.processor, input_text=input_ids, images=images)
        return rope1d_record(output, dtypes=True)


def write_checkpoint_files(model_dir, out):
    """The files Rust resolves Kimi-K3's spec from, config.json cut to its keys."""
    out.mkdir(exist_ok=True)
    config = json.loads((model_dir / "config.json").read_text())
    keys = ("model_type", "media_placeholder_token_id")
    (out / "config.json").write_text(
        json.dumps({key: config[key] for key in keys}, indent=2) + "\n"
    )
    processor = (model_dir / "preprocessor_config.json").read_text()
    (out / "preprocessor_config.json").write_text(processor)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model")
    parser.add_argument("--revision")
    parser.add_argument(
        "--server-args-from",
        type=Path,
        help="publish another checkpoint's server args; Kimi-K3.1-Pro's need CUDA, "
        "and the image path reads only their multimodal settings",
    )
    args = parser.parse_args()
    revision = args.revision or HfApi().model_info(args.model).sha
    model_dir = Path(
        snapshot_download(
            args.model,
            revision=revision,
            allow_patterns=CHECKPOINT_FILES,
            ignore_patterns=["modeling_*"],
            # Offline, a snapshot whose tree listing is not cached still resolves.
            local_files_only=HF_HUB_OFFLINE,
        )
    )
    with tempfile.TemporaryDirectory() as scratch:
        record_cases(
            model=args.model,
            revision=revision,
            cases=(
                (name, images, placeholders, {"media_proc_cfg": overrides})
                for name, images, placeholders, overrides in cases()
            ),
            make_path=lambda config: PythonPath(
                checkpoint(model_dir, config["media_proc_cfg"], scratch),
                args.server_args_from,
            ),
            extra=EXTRA,
            known_gaps=KNOWN_GAPS,
        )
    write_checkpoint_files(model_dir, FIXTURES / args.model.split("/")[-1].lower())


if __name__ == "__main__":
    main()
