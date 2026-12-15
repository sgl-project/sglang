"""Record SGLang's Python CPU path for Llama 4 images as
`tests/fixtures/mm_parity/llama-4-scout-17b-16e-instruct.json`.

The reference is `Mllama4ImageProcessor` over the torchvision
`Llama4ImageProcessor`, the only class Transformers ships, so every
`--image-processor-backend` runs it. Rust resolves the spec from the checkpoint
files in `tests/fixtures/mm_parity/llama-4-scout/`, a copy cut to the fields it
reads; each case records the spec SGLang's Rust MM gate resolves:

    python tests/scripts/generate_mm_llama4_parity.py \
        meta-llama/Llama-4-Scout-17B-16E-Instruct --revision <sha>
"""

import argparse
from pathlib import Path

from generate_mm_dsv41_parity import BUDGET
from generate_mm_parity import (
    CORPUS,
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
from sglang.srt.multimodal.processors.mllama4 import (  # noqa: E402
    Mllama4ImageProcessor,
)
from sglang.srt.rust_server.multimodal import RustMmModelDirSpec  # noqa: E402

# Canvas boundaries at 336-pixel tiles: the smallest image, a canvas the image
# fills exactly, and a strip one pixel high.
SHAPES = {
    "one_1x1.png": lambda: encode(Image.fromarray(gradient(1, 1, 22)), "PNG"),
    "on_tile_672x336.png": lambda: encode(
        Image.fromarray(gradient(672, 336, 23, noise=0)), "PNG"
    ),
    "thin_3080x1.png": lambda: encode(Image.fromarray(gradient(3080, 1, 24)), "PNG"),
}

# Past the 16-tile limit, and the aspect limit on both sides.
LARGE = ["large_1500x1200.png", "wide_43000x20.png", "tall_20x43000.png"]


def cases():
    """(name, images, placeholders) per case."""
    for name in (*CORPUS, *SHAPES, *LARGE):
        yield name, [name], 1
    yield "two images", ["rgb_96x80.png", "large_800x600.jpg"], 2
    yield "two placeholders, one image", ["rgb_96x80.png"], 2


class PythonPath:
    """SGLang's Llama 4 processor over one checkpoint, on the CPU."""

    def __init__(self, model_dir):
        server_args = mm_server_args(disable_fast_image_processor=False, revision=None)
        publish_server_args(model_dir)
        self.hf_config = get_config(str(model_dir), trust_remote_code=False)
        self.hf_processor = get_processor(str(model_dir))
        self.processor = Mllama4ImageProcessor(
            self.hf_config, server_args, self.hf_processor, None, skip_mm_pool=True
        )
        # The CPU path: PIL decode (read by a classmethod) and CPU image kernels.
        Mllama4ImageProcessor.gpu_image_decode = False
        self.processor._fast_image_processor_device = lambda _processor: "cpu"
        spec = gate_spec(
            hf_config=self.hf_config,
            processor=self.hf_processor,
            server_args=server_args,
            model_path=str(model_dir),
        )
        assert isinstance(spec, RustMmModelDirSpec), spec
        self.spec = spec_json(spec)

    def prompt(self, num_images):
        """The chat template's user turn with one `<|image|>` per image."""
        text = (
            "<|begin_of_text|><|header_start|>user<|header_end|>\n\n"
            + "<|image|>" * num_images
            + "Describe.<|eot|><|header_start|>assistant<|header_end|>\n\n"
        )
        return self.hf_processor.tokenizer.encode(text, add_special_tokens=False)

    def run(self, input_ids, images):
        output = process(processor=self.processor, input_text=input_ids, images=images)
        return rope1d_record(output)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model")
    parser.add_argument("--revision")
    args = parser.parse_args()
    revision = args.revision or HfApi().model_info(args.model).sha
    model_dir = Path(
        snapshot_download(args.model, revision=revision, allow_patterns=PROCESSOR_FILES)
    )
    record_cases(
        model=args.model,
        revision=revision,
        cases=(
            (name, images, placeholders, {}) for name, images, placeholders in cases()
        ),
        make_path=lambda _config: PythonPath(model_dir),
        extra={**BUDGET, **SHAPES},
        model_dir="llama-4-scout",
    )


if __name__ == "__main__":
    main()
