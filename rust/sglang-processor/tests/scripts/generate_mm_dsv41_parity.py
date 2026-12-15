"""Record SGLang's Python CPU path for DeepSeek-V4.1 images as
`tests/fixtures/mm_parity/deepseek-v4.1-flash.json`.

The reference is `DeepseekV41ImageProcessor` with `--image-processor-backend pil`:
PIL decode, then its own PIL resize, pad and patchify. The default `auto`
backend resizes with sglang-mm's kernel instead, which on this corpus gives the
same values except for `tall_20x43000.png`. The checkpoint ships no processor
file, so the processor reads its vision values from `hf_config`; each case records the spec
SGLang's Rust MM gate resolves from that `hf_config`, so the Rust test replays
it as it does the Qwen-VL fixtures:

    python tests/scripts/generate_mm_dsv41_parity.py \
        deepseek-ai/DeepSeek-V4.1-Flash --revision <sha> --model-dir <dir>

`--model-dir` needs only config.json and the tokenizer files.
"""

import argparse
from pathlib import Path

from generate_mm_parity import (
    PROCESSOR_FILES,
    encode,
    gate_spec,
    gradient,
    mm_server_args,
    process,
    publish_server_args,
    record_cases,
    rope1d_record,
    spec_json,
)
from huggingface_hub import HfApi, snapshot_download
from PIL import Image

from sglang.test.test_utils import maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt.hf_transformers.config import get_config  # noqa: E402
from sglang.srt.hf_transformers.processor import get_processor  # noqa: E402
from sglang.srt.multimodal.processors.deepseek_v41 import (  # noqa: E402
    DeepseekV41ImageProcessor,
)
from sglang.srt.rust_server.multimodal import RustMmDeepseekV41Spec  # noqa: E402

# Shapes past the 1024-token budget at this checkpoint's geometry: the general
# shrink, and its single-row and single-column limits.
BUDGET = {
    "large_1500x1200.png": lambda: encode(
        Image.fromarray(gradient(1500, 1200, 19, noise=0)), "PNG"
    ),
    "wide_43000x20.png": lambda: encode(
        Image.fromarray(gradient(43000, 20, 20, noise=0)), "PNG"
    ),
    "tall_20x43000.png": lambda: encode(
        Image.fromarray(gradient(20, 43000, 21, noise=0)), "PNG"
    ),
}

# A width cap that the odd aspect exceeds, so that image is stretched, not padded.
MAX_WH_RATIO = {"vision_config": {"max_wh_ratio": 10.0}}


def cases():
    """(name, images, placeholders, --json-model-override-args) per case."""
    for name in (
        "tiny_10x10.png",
        "rgba_80x60.png",
        "gray16_40x30.png",
        "large_800x600.jpg",
        "aspect_201_4020x20.png",
        *BUDGET,
    ):
        yield name, [name], 1, None
    yield "two images", ["rgb_96x80.png", "rgb_333x251.jpg"], 2, None
    yield "two placeholders, one image", ["rgb_96x80.png"], 2, None
    for name in ("aspect_201_4020x20.png", "large_800x600.jpg"):
        yield f"{name} max_wh_ratio", [name], 1, MAX_WH_RATIO


class PythonPath:
    """SGLang's DeepSeek-V4.1 processor over one checkpoint and one hf_config."""

    def __init__(self, model_dir, overrides):
        server_args = mm_server_args(image_processor_backend="pil")
        publish_server_args(model_dir, image_processor_backend="pil")
        self.hf_config = get_config(
            str(model_dir), trust_remote_code=False, model_override_args=overrides
        )
        self.tokenizer = get_processor(str(model_dir))
        self.processor = DeepseekV41ImageProcessor(
            self.hf_config, server_args, self.tokenizer, None, skip_mm_pool=True
        )
        assert self.processor.preprocess_backend == "cpu"
        spec = gate_spec(hf_config=self.hf_config, processor=self.tokenizer)
        assert isinstance(spec, RustMmDeepseekV41Spec), spec
        self.spec = spec_json(spec)

    def prompt(self, num_images):
        """Text, one image placeholder per image, then text."""
        tokens = self.tokenizer.encode
        return (
            tokens("Look:", add_special_tokens=False)
            + [self.hf_config.image_token_id] * num_images
            + tokens("Describe.", add_special_tokens=False)
        )

    def run(self, input_ids, images):
        output = process(processor=self.processor, input_text=input_ids, images=images)
        return rope1d_record(output)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model")
    parser.add_argument("--revision")
    parser.add_argument(
        "--model-dir", help="a local copy of the checkpoint's config and tokenizer"
    )
    args = parser.parse_args()
    revision = args.revision or HfApi().model_info(args.model).sha
    model_dir = Path(
        args.model_dir
        or snapshot_download(
            args.model, revision=revision, allow_patterns=PROCESSOR_FILES
        )
    )
    record_cases(
        model=args.model,
        revision=revision,
        cases=(
            (name, images, placeholders, {"model_override_args": overrides})
            for name, images, placeholders, overrides in cases()
        ),
        make_path=lambda config: PythonPath(model_dir, config["model_override_args"]),
        extra=BUDGET,
    )


if __name__ == "__main__":
    main()
