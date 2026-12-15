"""Record SGLang's Python CPU path for Inkling images as
`tests/fixtures/mm_parity/inkling-small.json`.

The reference is `InklingMultimodalProcessor`: it takes the rendered ids and
reads each image's raw bytes without the EXIF orientation. Rust resolves the
spec from the checkpoint files in `tests/fixtures/mm_parity/inkling-small/`,
a copy cut to the fields it reads; each case records the spec SGLang's Rust MM
gate resolves for that copy:

    python tests/scripts/generate_mm_inkling_parity.py \
        thinkingmachines/Inkling-Small --revision <sha>
"""

import argparse
import asyncio
import copy
from pathlib import Path
from types import SimpleNamespace

from generate_mm_parity import (
    PROCESSOR_FILES,
    gate_spec,
    mm_server_args,
    publish_server_args,
    record_cases,
    rope1d_record,
    spec_json,
)
from huggingface_hub import HfApi, snapshot_download

from sglang.test.test_utils import maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt.hf_transformers.config import get_config  # noqa: E402
from sglang.srt.hf_transformers.processor import get_processor  # noqa: E402
from sglang.srt.multimodal.processors.inkling import (  # noqa: E402
    InklingMultimodalProcessor,
)
from sglang.srt.parser.inkling_tokenizer import (  # noqa: E402
    CONTENT_IMAGE,
    IMAGE_TOKEN_ID,
)
from sglang.srt.rust_server.multimodal import RustMmModelDirSpec  # noqa: E402


class PythonPath:
    """SGLang's Inkling processor over one checkpoint, on the CPU."""

    def __init__(self, model_dir):
        server_args = mm_server_args(revision=None)
        publish_server_args(model_dir, device="cpu")
        self.hf_config = get_config(str(model_dir), trust_remote_code=False)
        self.hf_processor = get_processor(str(model_dir))
        self.tokenizer = self.hf_processor.tokenizer
        self.processor = InklingMultimodalProcessor(
            self.hf_config, server_args, self.hf_processor, None, skip_mm_pool=True
        )
        # The copy has no audio tower, which the gate refuses.
        image_only = copy.deepcopy(self.hf_config)
        image_only.audio_config.decoder_dmodel = None
        spec = gate_spec(
            hf_config=image_only,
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
                image_data=images, request_obj=SimpleNamespace(input_ids=input_ids)
            )
        )
        return rope1d_record(output, dtypes=True)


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
            (name, [name], 1, {})
            for name in ("rgb_333x251.jpg", "exif_orientation6_64x48.jpg")
        ),
        make_path=lambda _config: PythonPath(model_dir),
        model_dir="inkling-small",
    )


if __name__ == "__main__":
    main()
