"""Record SGLang's Python CPU path for Gemma 4 images as
`tests/fixtures/mm_parity/<model>.json`.

The reference is `Gemma4SGLangProcessor` on the chat path: it takes the prompt
text, decodes with PIL and applies the EXIF orientation, then runs the HF image
processor on CPU. Rust resolves the spec from the checkpoint directory, so this
also writes the checkpoint files `spec_from_model_dir` reads, cut to the
entries it reads, to `tests/fixtures/mm_parity/<model>/`:

    python tests/scripts/generate_mm_gemma4_parity.py google/gemma-4-31B-it \
        --revision <sha>
"""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

from generate_mm_dsv41_parity import BUDGET
from generate_mm_parity import (
    CORPUS,
    FIXTURES,
    PROCESSOR_FILES,
    RESIZE_SHAPES,
    gate_spec,
    mm_server_args,
    process,
    publish_server_args,
    record_cases,
    rope1d_record,
    spec_json,
)
from huggingface_hub import HfApi, snapshot_download
from transformers import AutoConfig

from sglang.test.test_utils import maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt.hf_transformers.processor import get_processor  # noqa: E402
from sglang.srt.multimodal.processors.gemma4 import (  # noqa: E402
    Gemma4SGLangProcessor,
)
from sglang.srt.rust_server.multimodal import RustMmModelDirSpec  # noqa: E402


def cases():
    """(name, images, backend) per case."""
    for name in (*CORPUS, *BUDGET):
        yield name, [name], "auto"
    for name in (*RESIZE_SHAPES, "large_1500x1200.png", "wide_43000x20.png"):
        yield f"{name} pil", [name], "pil"
    yield "two images", ["rgb_96x80.png", "rgb_333x251.jpg"], "auto"


class PythonPath:
    """SGLang's Gemma 4 processor over one checkpoint and one backend."""

    def __init__(self, model_dir, revision, backend):
        server_args = mm_server_args(image_processor_backend=backend)
        publish_server_args(
            model_dir,
            device="cpu",
            mm_process_config={},
            image_processor_backend=backend,
        )
        self.hf_config = AutoConfig.from_pretrained(model_dir)
        processor = get_processor(str(model_dir), image_processor_backend=backend)
        self.tokenizer = processor.tokenizer
        self.processor = Gemma4SGLangProcessor(
            self.hf_config, server_args, processor, None, skip_mm_pool=True
        )
        assert self.processor.apply_exif_orientation
        # The CPU path: PIL decode (read by a classmethod) and CPU image kernels.
        Gemma4SGLangProcessor.gpu_image_decode = False
        self.processor._fast_image_processor_device = lambda _processor: "cpu"
        spec = gate_spec(
            hf_config=self.hf_config,
            processor=processor,
            server_args=SimpleNamespace(revision=revision),
            model_path=str(model_dir),
        )
        assert isinstance(spec, RustMmModelDirSpec), spec
        self.spec = {
            field: value
            for field, value in spec_json(spec).items()
            if value is not None
        }

    def prompt(self, num_images):
        """A rendered chat turn's ids, which the Rust server tokenizes."""
        text = (
            "<bos><|turn>user\n"
            + "<|image|>" * num_images
            + "Describe.<turn|>\n<|turn>model\n"
        )
        input_ids = self.tokenizer.encode(text, add_special_tokens=False)
        assert self.tokenizer.decode(input_ids) == text
        return input_ids

    def run(self, input_ids, images):
        # The Python chat path hands the processor text;
        # ids would drop <|image> and <image|>.
        text = self.tokenizer.decode(input_ids)
        output = process(processor=self.processor, input_text=text, images=images)
        return rope1d_record(output, dtypes=True)


def write_checkpoint(model_dir, out):
    """The files `spec_from_model_dir` reads, cut to the entries it reads."""
    config = json.loads((model_dir / "config.json").read_text())
    tokenizer_config = json.loads((model_dir / "tokenizer_config.json").read_text())
    markers = ("image_token", "boi_token", "eoi_token")
    contents = {tokenizer_config[key] for key in markers} | {"<|video|>"}
    added_tokens = json.loads((model_dir / "tokenizer.json").read_text())[
        "added_tokens"
    ]
    files = {
        "config.json": {
            **{
                key: config[key]
                for key in (
                    "model_type",
                    "image_token_id",
                    "boi_token_id",
                    "eoi_token_id",
                    "video_token_id",
                )
            },
            "vision_config": {
                key: config["vision_config"][key]
                for key in ("patch_size", "pooling_kernel_size")
            },
        },
        "processor_config.json": json.loads(
            (model_dir / "processor_config.json").read_text()
        ),
        "tokenizer_config.json": {
            key: tokenizer_config[key] for key in ("processor_class", *markers)
        },
        "tokenizer.json": {
            "added_tokens": [
                token for token in added_tokens if token["content"] in contents
            ]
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
    model_dir = Path(
        snapshot_download(args.model, revision=revision, allow_patterns=PROCESSOR_FILES)
    )
    name = args.model.split("/")[-1].lower()
    write_checkpoint(model_dir, FIXTURES / name)
    record_cases(
        model=args.model,
        revision=revision,
        cases=(
            (case, images, len(images), {"image_processor_backend": backend})
            for case, images, backend in cases()
        ),
        make_path=lambda config: PythonPath(
            model_dir, revision, config["image_processor_backend"]
        ),
        extra=BUDGET,
        model_dir=name,
    )


if __name__ == "__main__":
    main()
