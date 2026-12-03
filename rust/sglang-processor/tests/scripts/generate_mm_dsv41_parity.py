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
import asyncio
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import PIL
import torch
from generate_mm_parity import (
    FIXTURES,
    IMAGES,
    KNOWN_GAPS,
    PROCESSOR_FILES,
    corpus_bytes,
    dump,
    encode,
    gradient,
    sha256,
)
from huggingface_hub import HfApi, snapshot_download
from PIL import Image

from sglang.test.test_utils import maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt.hf_transformers.config import get_config  # noqa: E402
from sglang.srt.hf_transformers.processor import get_processor  # noqa: E402
from sglang.srt.managers.multimodal_processor import import_processors  # noqa: E402
from sglang.srt.multimodal.processors.deepseek_v41 import (  # noqa: E402
    DeepseekV41ImageProcessor,
)
from sglang.srt.runtime_context import publish, reset_context  # noqa: E402
from sglang.srt.rust_server.multimodal import (  # noqa: E402
    RustMmDeepseekV41Spec,
    RustMmProcessor,
)
from sglang.srt.server_args import ServerArgs  # noqa: E402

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


def image_bytes(name):
    path = IMAGES / name
    if name in BUDGET and not path.exists():
        path.write_bytes(BUDGET[name]())
    return corpus_bytes(name)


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
        server_args = SimpleNamespace(
            model_impl="sglang",
            mm_feature_transport="cpu",
            mm_enable_dp_encoder=False,
            image_processor_backend="pil",
            skip_tokenizer_init=False,
            mm_preprocess_cache_size_mb=0,
            trust_mm_content_hashes=False,
            tp_size=1,
            dist_init_addr=None,
            mm_process_config={},
            mm_io_worker_num=1,
            mm_processor_worker_num=1,
            tokenizer_worker_num=1,
            base_gpu_id=0,
            rl_on_policy_target=None,
            allowed_media_domains=[],
            media_url_max_file_size_mb=64,
        )
        publish(
            ServerArgs(
                model_path=str(model_dir),
                model_impl="sglang",
                mm_feature_transport="cpu",
                image_processor_backend="pil",
            ),
            role="tokenizer",
        )
        self.hf_config = get_config(
            str(model_dir), trust_remote_code=False, model_override_args=overrides
        )
        self.tokenizer = get_processor(str(model_dir))
        self.processor = DeepseekV41ImageProcessor(
            self.hf_config, server_args, self.tokenizer, None, skip_mm_pool=True
        )
        assert self.processor.preprocess_backend == "cpu"
        self.spec = self.rust_spec()

    def rust_spec(self):
        """The Dynamo `ProcessorSpec` the Rust server gets, from SGLang's own gate."""
        import_processors("sglang.srt.multimodal.processors")
        # Skip __init__: it would load the processor again.
        host = RustMmProcessor.__new__(RustMmProcessor)
        host.model_config = SimpleNamespace(hf_config=self.hf_config)
        host._processor = self.tokenizer
        spec = host.resolve_spec()
        assert isinstance(spec, RustMmDeepseekV41Spec), spec
        spec = json.loads(spec.rust_json())
        del spec["feature_shm"]
        return spec

    def close(self):
        self.processor.io_executor.shutdown()
        self.processor.cpu_executor.shutdown()
        reset_context()

    def prompt(self, num_images):
        """Text, one image placeholder per image, then text."""
        tokens = self.tokenizer.encode
        return (
            tokens("Look:", add_special_tokens=False)
            + [self.hf_config.image_token_id] * num_images
            + tokens("Describe.", add_special_tokens=False)
        )

    def run(self, input_ids, images):
        output = asyncio.run(
            self.processor.process_mm_data_async(
                image_data=images,
                input_text=input_ids,
                request_obj=SimpleNamespace(
                    video_data=None, audio_data=None, rid="parity"
                ),
            )
        )
        assert output.mrope_positions is None
        features = [
            item.feature.detach().cpu().contiguous() for item in output.mm_items
        ]
        assert all(feature.dtype == torch.bfloat16 for feature in features)
        return {
            "input_ids_sha256": sha256(np.asarray(output.input_ids, dtype="<i4")),
            "num_input_ids": len(output.input_ids),
            "offsets": [
                [list(span) for span in item.offsets] for item in output.mm_items
            ],
            "feature_shapes": [list(feature.shape) for feature in features],
            "feature_sha256": [
                sha256(feature.view(torch.int16).numpy().astype("<i2"))
                for feature in features
            ],
            "model_kwargs": [item.model_specific_data for item in output.mm_items],
        }


def record(path, input_ids, images):
    try:
        return {"expected": path.run(input_ids, images)}
    except Exception as error:  # noqa: BLE001 -- the rejection is the recorded result
        return {"error": f"{type(error).__name__}: {error}"}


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

    fixture = {
        "model": args.model,
        "revision": revision,
        # The PIL backend's bicubic output changes across Pillow releases.
        "pillow": PIL.__version__,
        "cases": [],
    }
    paths = {}
    for name, image_names, placeholders, overrides in cases():
        key = json.dumps(overrides)
        if key not in paths:
            paths[key] = PythonPath(model_dir, overrides)
        path = paths[key]
        input_ids = path.prompt(placeholders)
        images = [image_bytes(image) for image in image_names]
        case = {
            "name": name,
            "images": image_names,
            "model_override_args": overrides,
            "spec": path.spec,
            "input_ids": input_ids,
            **record(path, input_ids, images),
        }
        gaps = [KNOWN_GAPS[image] for image in image_names if image in KNOWN_GAPS]
        if gaps:
            case["known_gap"] = "; ".join(gaps)
        fixture["cases"].append(case)
        print(name, "error" if "error" in case else "ok")
    for path in paths.values():
        path.close()

    out = FIXTURES / f"{args.model.split('/')[-1].lower()}.json"
    out.write_text(dump(fixture))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
