"""Record SGLang's Python CPU path for Kimi-K2.5 images as
`tests/fixtures/mm_parity/kimi-k2.5.json`.

The reference is `KimiK2_5VLImageProcessor` under
`SGLANG_FORCE_CPU_IMAGE_PREPROCESSING`: PIL decode with the EXIF orientation,
then the checkpoint's own `KimiK25Processor` (PIL bicubic resize, zero pad,
numpy normalize). Each case records the `media_proc_cfg` values that processor
reads as Dynamo's `KimiK25Spec`, so the Rust test replays it offline; the
`in_patch_limit` cases rewrite `preprocessor_config.json` so that every
format goes through the resize:

    python tests/scripts/generate_mm_kimi_k25_parity.py \
        moonshotai/Kimi-K2.5 --revision <sha>

It also writes `kimi-k2.5/`, the checkpoint files Rust resolves the spec from.
"""

import argparse
import json
import tempfile
from pathlib import Path
from types import SimpleNamespace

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
from PIL import Image

from sglang.test.test_utils import maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt.environ import envs  # noqa: E402

# Read when the processor module loads: the CPU path, with PIL decode.
envs.SGLANG_FORCE_CPU_IMAGE_PREPROCESSING.set(True)

from sglang.srt.hf_transformers.config import get_config  # noqa: E402
from sglang.srt.hf_transformers.processor import get_processor  # noqa: E402
from sglang.srt.multimodal.processors.kimi_k25 import (  # noqa: E402
    KimiK2_5VLImageProcessor,
)
from sglang.srt.rust_server.multimodal import RustMmModelDirSpec  # noqa: E402

# The checkpoint's processor is remote code with a tiktoken vocabulary.
CHECKPOINT_FILES = [*PROCESSOR_FILES, "tiktoken.model", "*.py"]
# The `media_proc_cfg` keys `KimiK25Spec` takes.
SPEC_KEYS = (
    "patch_size",
    "merge_kernel_size",
    "in_patch_limit",
    "patch_limit_on_one_side",
    "image_mean",
    "image_std",
    "fixed_output_tokens",
)
# An 8-bit gray image with alpha (mode LA), which CORPUS lacks.
GRAY_ALPHA = {
    "gray_alpha_64x48.png": lambda: encode(
        Image.fromarray(gradient(64, 48, 22, channels=2)), "PNG"
    ),
}
# Past the shipped 7168-pixel side: each downscales to that side.
SIDE_CAP = ["wide_43000x20.png", "tall_20x43000.png"]
# A 4-patch budget resizes every format; the 40x30 PNGs and tiny_10x10.png fit it.
SMALL = {"in_patch_limit": 4}
RESIZED = [
    name
    for name in (*CORPUS, *GRAY_ALPHA)
    if not name.endswith("_40x30.png") and name != "tiny_10x10.png"
]
BLOCK = "<|media_begin|>image<|media_content|><|media_pad|><|media_end|>"


def cases():
    """(name, images, placeholders, media_proc_cfg overrides) per case."""
    for name in (*CORPUS, *GRAY_ALPHA, "large_1500x1200.png", *SIDE_CAP):
        yield name, [name], 1, None
    two = ["rgb_96x80.png", "rgb_333x251.jpg"]
    yield "two images", two, 2, None
    yield "two placeholders, one image", ["rgb_96x80.png"], 2, None
    for name in RESIZED:
        yield f"{name} small", [name], 1, SMALL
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
    """SGLang's Kimi-K2.5 processor over one checkpoint directory."""

    def __init__(self, model_dir):
        server_args = mm_server_args()
        publish_server_args(model_dir, trust_remote_code=True)
        self.hf_config = get_config(str(model_dir), trust_remote_code=True)
        self.hf_processor = get_processor(str(model_dir), trust_remote_code=True)
        self.processor = KimiK2_5VLImageProcessor(
            self.hf_config, server_args, self.hf_processor, None, skip_mm_pool=True
        )
        # SGLang's Rust MM gate serves this checkpoint as a model-dir family.
        spec = gate_spec(
            hf_config=self.hf_config,
            processor=self.hf_processor,
            server_args=SimpleNamespace(revision=None),
            model_path=str(model_dir),
        )
        assert isinstance(spec, RustMmModelDirSpec), spec
        assert spec.family == "kimi_k25", spec
        cfg = self.hf_processor.media_processor.media_proc_cfg
        self.spec = {
            "family": "kimi_k25",
            "image_token_id": self.hf_config.media_placeholder_token_id,
            **{key: cfg[key] for key in SPEC_KEYS},
        }

    def prompt(self, num_images):
        """Text, then one chat-template image block per image, then text."""
        return self.hf_processor.tokenizer.encode(
            "Look: " + BLOCK * num_images + "Describe."
        )

    def run(self, input_ids, images):
        output = process(processor=self.processor, input_text=input_ids, images=images)
        return rope1d_record(output)


def write_checkpoint_files(model_dir, out):
    """The files Rust resolves Kimi-K2.5's spec from, config.json cut to its keys."""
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
    args = parser.parse_args()
    revision = args.revision or HfApi().model_info(args.model).sha
    model_dir = Path(
        snapshot_download(
            args.model,
            revision=revision,
            allow_patterns=CHECKPOINT_FILES,
            ignore_patterns=["modeling_*"],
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
                checkpoint(model_dir, config["media_proc_cfg"], scratch)
            ),
            extra=GRAY_ALPHA,
        )
    write_checkpoint_files(model_dir, FIXTURES / args.model.split("/")[-1].lower())


if __name__ == "__main__":
    main()
