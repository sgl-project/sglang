import io
import random
import warnings
from argparse import Namespace
from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np
import pybase64
from PIL import Image
from transformers import AutoConfig, AutoProcessor

from sglang.benchmark.datasets.common import (
    BaseDataset,
    DatasetRow,
    compute_random_lens,
    gen_mm_prompt,
)
from sglang.benchmark.utils import get_processor


@dataclass
class ImageDataset(BaseDataset):
    num_requests: int
    image_count: int
    input_len: int
    output_len: int
    range_ratio: float
    image_content: str
    image_format: str
    image_resolution: str
    backend: str
    random_image_count: bool
    seed: int

    @classmethod
    def from_args(cls, args: Namespace) -> "ImageDataset":
        return cls(
            num_requests=args.num_prompts,
            image_count=args.image_count,
            input_len=args.random_input_len,
            output_len=args.random_output_len,
            range_ratio=args.random_range_ratio,
            image_content=args.image_content,
            image_format=args.image_format,
            image_resolution=args.image_resolution,
            backend=args.backend,
            random_image_count=args.random_image_count,
            seed=args.seed,
        )

    def load(self, tokenizer=None, model_id=None) -> List[DatasetRow]:
        processor = get_processor(model_id)
        image_token_id = get_image_token_id(processor, model_id)
        # Processor initialization may consume global RNG state. Reset it here so
        # --seed fixes the generated prompts, image sizes, and image contents.
        random.seed(self.seed)
        np.random.seed(self.seed)
        return sample_image_requests(
            num_requests=self.num_requests,
            image_count=self.image_count,
            input_len=self.input_len,
            output_len=self.output_len,
            range_ratio=self.range_ratio,
            processor=processor,
            image_content=self.image_content,
            image_format=self.image_format,
            image_resolution=self.image_resolution,
            backend=self.backend,
            random_image_count=self.random_image_count,
            image_token_id=image_token_id,
        )


def get_image_token_id(processor, model_id: Optional[str]) -> Optional[int]:
    """Return the image placeholder token id that random prompt text must avoid.

    A checkpoint that ships no multimodal processor (e.g. DeepSeek-V4.1) loads as
    a bare tokenizer without ``image_token_id``. If the random text then samples
    the placeholder token, the server sees an extra image placeholder and rejects
    the request, so read the id from the model config instead.
    """
    image_token_id = getattr(processor, "image_token_id", None)
    if image_token_id is not None or hasattr(processor, "tokenizer") or not model_id:
        return image_token_id
    try:
        config = AutoConfig.from_pretrained(model_id, trust_remote_code=True)
    except Exception:
        return None
    return getattr(config, "image_token_id", None)


def parse_image_resolution(image_resolution: str) -> Tuple[int, int]:
    """Parse image resolution into (width, height).

    Supports presets '1080p', '720p', '360p' and custom 'heightxwidth' format
    (e.g., '1080x1920' means height=1080, width=1920).
    """
    resolution_to_size = {
        "4k": (3840, 2160),
        "1080p": (1920, 1080),
        "720p": (1280, 720),
        "360p": (640, 360),
    }
    if image_resolution in resolution_to_size:
        return resolution_to_size[image_resolution]

    res = image_resolution.strip().lower()
    if "x" in res:
        parts = res.split("x")
        if len(parts) == 2 and parts[0].isdigit() and parts[1].isdigit():
            height = int(parts[0])
            width = int(parts[1])
            if height > 0 and width > 0:
                return (width, height)

    raise ValueError(
        f"Unsupported image resolution: {image_resolution}. "
        "Choose from 4k, 1080p, 720p, 360p, or provide custom 'heightxwidth' (e.g., 1080x1920)."
    )


def parse_random_image_resolution(
    image_resolution: str,
) -> Optional[Tuple[Tuple[int, int], Tuple[int, int]]]:
    """Parse ``random:<min_h>x<min_w>-<max_h>x<max_w>`` image bounds.

    Returns ``None`` for fixed resolutions. The returned dimensions are
    ``(width, height)`` pairs, matching :func:`parse_image_resolution`.
    """

    prefix = "random:"
    if not image_resolution.strip().lower().startswith(prefix):
        return None

    bounds = image_resolution.strip()[len(prefix) :].split("-", maxsplit=1)
    if len(bounds) != 2:
        raise ValueError(
            "Random image resolution must be 'random:<min_h>x<min_w>-"
            "<max_h>x<max_w>', for example 'random:256x256-1024x1024'."
        )

    min_width, min_height = parse_image_resolution(bounds[0])
    max_width, max_height = parse_image_resolution(bounds[1])
    if min_width > max_width or min_height > max_height:
        raise ValueError("Random image resolution minimum cannot exceed maximum.")
    return (min_width, min_height), (max_width, max_height)


def resolve_image_placeholder(processor) -> Optional[str]:
    """Return the model's own image placeholder string, or None if undiscoverable.

    A processor may expose no chat template yet still know which token marks an
    image, either as a string (``image_token``) or as an id (``image_token_id``).
    """
    token = getattr(processor, "image_token", None)
    if isinstance(token, str) and token:
        return token

    token_id = getattr(processor, "image_token_id", None)
    tokenizer = getattr(processor, "tokenizer", None)
    if token_id is None or tokenizer is None:
        return None
    try:
        decoded = tokenizer.decode([token_id])
    except Exception:  # noqa: BLE001 - unknown tokenizer; use the generic tag instead
        return None
    return decoded or None


def render_with_tokenizer_template(processor, content) -> Optional[str]:
    """Render one user turn with the processor's tokenizer template, or None.

    Used when the processor itself exposes no chat template but its tokenizer
    does, which happens for checkpoints shipping ``chat_template.jinja``.
    """
    tokenizer = getattr(processor, "tokenizer", None)
    if tokenizer is None or not getattr(tokenizer, "chat_template", None):
        return None
    try:
        return tokenizer.apply_chat_template(
            [{"role": "user", "content": content}],
            add_generation_prompt=True,
            tokenize=False,
        )
    except Exception:  # noqa: BLE001 - template may reject this content shape
        return None


def create_mm_data_row(
    text_prompt, images: list, images_base64, output_len, processor, backend
):
    # Set when the fallback renders both prompts with the tokenizer's template, so
    # the text-only length below is measured the same way as prompt_len. Mixing the
    # two (templated prompt_len, bare text_prompt_len) would fold the role
    # scaffolding into vision_prompt_len.
    text_only_fallback = None
    try:
        if type(processor).__name__ == "Phi4MMProcessor":
            # <|endoftext10|> is the image token used in the phi-4-multimodal model.
            content_items = text_prompt.replace("image 1", "|endoftext10|")
        else:
            content_items = [
                {"type": "image", "image": {"url": image_base64}}
                for image_base64 in images_base64
            ]
            content_items.append({"type": "text", "text": text_prompt})
        prompt_str = processor.apply_chat_template(
            [{"role": "user", "content": content_items}],
            add_generation_prompt=True,
            tokenize=False,
        )
    except Exception as e:
        # Note (Xinyuan): This is a workaround for an issue where some tokenizers do not support content as a list. (e.g. InternVL)
        print(f"Error applying chat template: {e}, falling back")
        # A processor can lack a chat template while its tokenizer still carries the
        # model's own one (some checkpoints ship chat_template.jinja, which the
        # tokenizer picks up but a remote-code processor may not). Prefer that: it
        # emits the model's real placeholder, once per image, plus the role
        # scaffolding, so prompt_len stays comparable to what the server tokenizes.
        placeholder = resolve_image_placeholder(processor)
        text_only_fallback = render_with_tokenizer_template(processor, text_prompt)
        prompt_str = (
            None
            if text_only_fallback is None
            else render_with_tokenizer_template(processor, content_items)
        )
        # A template with no image branch can stringify the content list instead,
        # putting the whole data URL in the prompt: prompt_len then counts the
        # payload and native /generate sends it as request text. Checked whatever
        # the placeholder is, since such a render is wrong even when the
        # placeholder check below cannot run.
        if prompt_str is not None and any(
            image_base64 in prompt_str for image_base64 in images_base64
        ):
            prompt_str = None
        # A template with no branch for image content renders the list as text and
        # returns normally, so a non-None result is not evidence that placeholders
        # were emitted; without this check that path would silently reproduce the
        # undercount. Reject only on a verifiable shortfall:
        #  - no resolvable placeholder leaves only the payload check above, but the
        #    hand-built prompt could not be spelled correctly either, so keep the
        #    render rather than discard a possibly-correct one for a certainly-generic
        #    one;
        #  - more placeholders than images is fine, since a template may expand one
        #    image into per-tile placeholders.
        if (
            prompt_str is not None
            and placeholder is not None
            and prompt_str.count(placeholder) < len(images_base64)
        ):
            prompt_str = None
        if prompt_str is None:
            # No usable template: hand-build a prompt instead. The placeholder must be
            # the one this model actually recognises, and there must be one per image,
            # because the processor only expands vision tokens for placeholders it
            # finds; a generic or missing tag silently yields a text-only prompt_len
            # and collapses vision_prompt_len to a couple of tokens.
            text_only_fallback = None
            if type(processor).__name__ == "MiniCPMOProcessor":
                prompt_str = f"(<image>./</image>){text_prompt}"
            else:
                prompt_str = (placeholder or "<image>") * len(
                    images_base64
                ) + text_prompt

    # Calculate total tokens (text + vision)
    if type(processor).__name__ in ("KimiK25Processor", "KimiK3Processor"):
        medias = [{"type": "image", "image": img} for img in images]
        prompt_len = processor(
            text=prompt_str,
            medias=medias,
            return_tensors="pt",
        )["input_ids"].numel()
    elif type(processor).__name__ == "VLChatProcessor":
        prompt_len = processor(
            prompt=prompt_str,
            images=images,
            force_batchify=False,
        )["input_ids"].numel()
    elif type(processor).__name__ == "DeepseekVLV2Processor":
        result = processor(
            conversations=prompt_str,
            images=images,
            inference_mode=True,
        )
        prompt_len = result.input_ids.numel()
    else:
        prompt_len = processor(
            text=[prompt_str],
            images=images,
            padding=False,
            return_tensors="pt",
        )["input_ids"].numel()

    # Calculate text-only tokens
    try:
        # Create text-only version of the prompt. When the fallback above rendered
        # prompt_str with the tokenizer's template, reuse that same rendering here so
        # both lengths include identical scaffolding and their difference is purely
        # vision tokens.
        text_only_prompt = text_only_fallback
        if text_only_prompt is None:
            text_only_prompt = processor.apply_chat_template(
                [{"role": "user", "content": text_prompt}],
                add_generation_prompt=True,
                tokenize=False,
            )
        text_prompt_len = processor(
            text=[text_only_prompt],
            padding=False,
            return_tensors="pt",
        )["input_ids"].numel()
    except Exception:
        # Fallback: just tokenize the text prompt directly
        tokenizer_to_use = (
            processor.tokenizer if hasattr(processor, "tokenizer") else processor
        )
        text_prompt_len = len(tokenizer_to_use.encode(text_prompt))

    # Vision tokens = total tokens - text tokens
    vision_prompt_len = prompt_len - text_prompt_len

    supported_backends = (
        "sglang",
        "sglang-native",
        "sglang-oai-chat",
        "vllm-chat",
        "lmdeploy-chat",
    )
    if backend not in supported_backends:
        raise ValueError(
            f"Image dataset only supports backends: {supported_backends}, "
            f"got '{backend}'."
        )

    # Chat-completions backends apply their own chat template, so send raw text.
    # Native SGLang /generate does not apply a template and needs the image
    # placeholder-bearing prompt generated by the processor.
    use_raw_prompt = backend in ("sglang-oai-chat", "vllm-chat", "lmdeploy-chat")

    return DatasetRow(
        prompt=text_prompt if use_raw_prompt else prompt_str,
        prompt_len=prompt_len,
        output_len=output_len,
        text_prompt_len=text_prompt_len,
        vision_prompt_len=vision_prompt_len,
        image_data=images_base64,
    )


def sample_image_requests(
    num_requests: int,
    image_count: int,
    input_len: int,
    output_len: int,
    range_ratio: float,
    processor: AutoProcessor,
    image_content: str,
    image_format: str,
    image_resolution: str,
    backend: str,
    random_image_count: bool = False,
    image_token_id: Optional[int] = None,
) -> List[DatasetRow]:
    """Generate requests with images.

    - If ``random_image_count`` is True, each request includes a random number of images between 1 and ``image_count``.
    - If ``random_image_count`` is False, each request includes exactly ``image_count`` images.
    - Supported resolutions: 4k (3840x2160), 1080p (1920x1080), 720p
      (1280x720), 360p (640x360), custom ``heightxwidth`` (e.g.,
      1080x1920), or ``random:<min_h>x<min_w>-<max_h>x<max_w>``.
    - Text lengths follow the 'random' dataset sampling rule. ``prompt_len``
      only counts text tokens and excludes image data.
    """

    random_resolution_bounds = parse_random_image_resolution(image_resolution)
    if random_resolution_bounds is None:
        width, height = parse_image_resolution(image_resolution)
        min_width = max_width = width
        min_height = max_height = height
    else:
        (min_width, min_height), (max_width, max_height) = random_resolution_bounds

    # Determine image counts for each request
    if random_image_count:
        # Random number of images per request
        image_counts = np.random.randint(1, image_count + 1, size=num_requests)
        total_images = np.sum(image_counts)
    else:
        # Fixed number of images per request
        image_counts = np.full(num_requests, image_count)
        total_images = image_count * num_requests

    # Check for potentially problematic combinations and warn user
    if max_width * max_height >= 1920 * 1080 and total_images >= 100:
        warnings.warn(
            f"High resolution (up to {max_width}x{max_height}) with {total_images} total images "
            f"may take a long time. Consider reducing resolution or image count.",
            UserWarning,
            stacklevel=2,
        )

    # Sample text lengths
    input_lens = compute_random_lens(
        full_len=input_len,
        range_ratio=range_ratio,
        num=num_requests,
    )
    output_lens = compute_random_lens(
        full_len=output_len,
        range_ratio=range_ratio,
        num=num_requests,
    )

    def _gen_random_image_data_uri() -> Tuple[Image.Image, str, int, Tuple[int, int]]:
        if random_resolution_bounds is None:
            width, height = min_width, min_height
        else:
            width = np.random.randint(min_width, max_width + 1)
            height = np.random.randint(min_height, max_height + 1)
        if image_content == "blank":
            # Generate blank white image
            arr = np.full((height, width, 3), 255, dtype=np.uint8)
        else:
            # Generate random colored image
            arr = (np.random.rand(height, width, 3) * 255).astype(np.uint8)
        img = Image.fromarray(arr)
        buf = io.BytesIO()
        img.save(buf, format=image_format, quality=85)
        encoded = pybase64.b64encode(buf.getvalue()).decode("utf-8")
        image_data = f"data:image/{image_format};base64,{encoded}"
        image_bytes = len(image_data.encode("utf-8"))
        return img, image_data, image_bytes, (width, height)

    image_pad_id = (
        image_token_id
        if image_token_id is not None
        else getattr(processor, "image_token_id", None)
    )

    dataset: List[DatasetRow] = []
    total_image_bytes = 0
    all_image_sizes: list[Tuple[int, int]] = []
    for i in range(num_requests):
        # Get the number of images for this request
        request_image_count = int(image_counts[i])

        # Generate text prompt
        text_prompt = gen_mm_prompt(
            processor.tokenizer if hasattr(processor, "tokenizer") else processor,
            image_pad_id,
            int(input_lens[i]),
        )

        # Generate image list
        images, images_base64, images_bytes, image_sizes = zip(
            *[_gen_random_image_data_uri() for _ in range(request_image_count)]
        )
        total_image_bytes += sum(images_bytes)
        all_image_sizes.extend(image_sizes)

        data_row = create_mm_data_row(
            text_prompt,
            list(images),
            list(images_base64),
            int(output_lens[i]),
            processor,
            backend,
        )
        dataset.append(data_row)

    # Print statistics
    print(f"#Input tokens: {np.sum([x.prompt_len for x in dataset])}")
    print(f"#Output tokens: {np.sum([x.output_len for x in dataset])}")
    print(f"#Total images: {total_images}")

    if random_image_count:
        print(
            f"#Images per request: min={np.min(image_counts)}, max={np.max(image_counts)}, mean={np.mean(image_counts):.2f}"
        )
    else:
        print(f"#Images per request: {image_count} (fixed)")

    if random_resolution_bounds is not None:
        widths, heights = zip(*all_image_sizes)
        print(
            "#Image resolution: "
            f"min={min(widths)}x{min(heights)}, "
            f"max={max(widths)}x{max(heights)}, "
            f"mean={np.mean(widths):.1f}x{np.mean(heights):.1f}"
        )

    # Detailed token breakdown (derived from dataset + input_lens)
    text_prompt_lens = np.array([r.text_prompt_len for r in dataset])
    vision_prompt_lens = np.array([r.vision_prompt_len for r in dataset])
    text_prompt_overheads = text_prompt_lens - input_lens
    stat_fields = [
        ("Raw text prompt tokens (without overhead)", input_lens),
        ("Text prompt tokens (with chat template)", text_prompt_lens),
        ("Text prompt overhead", text_prompt_overheads),
        ("Vision tokens", vision_prompt_lens),
    ]
    print("\n=== Token Breakdown (per request avg / total) ===")
    for label, vals in stat_fields:
        print(f"  {label}: avg={np.mean(vals):.1f}, total={np.sum(vals)}")

    print(
        f"\nCreated {len(dataset)} {image_content} {image_format} images with average {total_image_bytes // num_requests} bytes per request"
    )
    return dataset
