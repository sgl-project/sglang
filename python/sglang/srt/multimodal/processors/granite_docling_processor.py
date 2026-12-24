# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the SGLang project
"""Vendored HF processor for Granite Docling (IBM).

SGLang pins a transformers release that predates ``granite_docling``, so the
image processor and processor classes are ported here. The tiling follows the
checkpoint's recipe exactly:

  * a page is split on the (rows, cols) grid whose aspect ratio is closest to
    the page's, at most ``max_patches`` tiles and 16 per side;
  * pages selected by the dense rule (under-resolved at ``max_patches``, aspect
    ratio within the configured bounds) may use ``dense_max_patches`` tiles;
  * when a page is split, a 512x512 thumbnail of the whole page is appended as
    one more tile;
  * the prompt replaces every ``<image>`` placeholder with per-row
    ``<fake_token_around_image><row_r_col_c>`` + ``image_seq_len`` image tokens
    and a trailing ``<fake_token_around_image><global-img>`` thumbnail run.

Adapted from transformers (Apache-2.0), ``models/granite_docling``.
"""

import json
from functools import lru_cache
from typing import List, Optional, Sequence, Tuple, Union

import torch
import torch.nn.functional as F
from PIL import Image
from transformers import AutoTokenizer, BatchFeature, ProcessorMixin
from transformers.utils import cached_file, logging

logger = logging.get_logger(__name__)

OPENAI_CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
OPENAI_CLIP_STD = (0.26862954, 0.26130258, 0.27577711)

# Mirrors processor_config.json of ibm-granite/granite-docling-v2-2b.
DEFAULT_IMAGE_SIZE = 512
DEFAULT_PATCH_SIZE = 16
DEFAULT_SCALE_FACTOR = 2
DEFAULT_MAX_PATCHES = 32
DEFAULT_MIN_PATCHES = 1
DEFAULT_DENSE_MAX_PATCHES = 54
DEFAULT_DENSE_MAX_SCALE = 0.75
DEFAULT_DENSE_MIN_ASPECT = 0.0
DEFAULT_DENSE_MAX_ASPECT = 2.5
MAX_TILES_PER_SIDE = 16


@lru_cache(maxsize=100)
def get_optimal_tiled_canvas(
    original_image_size: Tuple[int, int],
    target_tile_size: Tuple[int, int],
    min_image_tiles: int,
    max_image_tiles: int,
) -> Tuple[int, int]:
    """Grid with the aspect ratio closest to the page's; ties favor more tiles
    until the covered area exceeds twice the page area."""
    possible_tile_arrangements = get_all_supported_aspect_ratios(
        min_image_tiles, max_image_tiles
    )
    original_height, original_width = original_image_size
    target_tile_height, target_tile_width = target_tile_size
    aspect_ratio = original_width / original_height
    area = original_width * original_height

    best_ratio_diff = float("inf")
    best_grid = (1, 1)
    for grid in possible_tile_arrangements:
        grid_aspect_ratio = grid[0] / grid[1]
        ratio_diff = abs(aspect_ratio - grid_aspect_ratio)
        if ratio_diff < best_ratio_diff:
            best_ratio_diff = ratio_diff
            best_grid = grid
        elif ratio_diff == best_ratio_diff:
            if area > 0.5 * target_tile_height * target_tile_width * grid[0] * grid[1]:
                best_grid = grid
    return best_grid


@lru_cache(maxsize=10)
def get_all_supported_aspect_ratios(
    min_image_tiles: int, max_image_tiles: int
) -> List[Tuple[int, int]]:
    """Allowed (width, height) tile grids; each side stops at 16 because the
    tokenizer only has <row_i_col_j> markers up to 16x16."""
    max_side = min(max_image_tiles, MAX_TILES_PER_SIDE)
    ratios = [
        (width, height)
        for width in range(1, max_side + 1)
        for height in range(1, max_side + 1)
        if min_image_tiles <= width * height <= max_image_tiles
    ]
    return sorted(ratios, key=lambda grid: grid[0] * grid[1])


def get_tile_budget(
    original_image_size: Tuple[int, int],
    target_tile_size: Tuple[int, int],
    min_image_tiles: int,
    max_image_tiles: int,
    dense_max_patches: int = 0,
    dense_max_scale: float = 0.0,
    dense_min_aspect: float = 0.0,
    dense_max_aspect: float = 0.0,
) -> int:
    """Most tiles of one page: ``dense_max_patches`` for under-resolved dense
    pages, otherwise ``max_image_tiles``."""
    if not dense_max_patches or (dense_max_scale <= 0 and dense_min_aspect <= 0):
        return max_image_tiles
    original_height, original_width = original_image_size
    if original_height <= 0 or original_width <= 0:
        return max_image_tiles
    aspect_ratio = original_width / original_height
    if dense_min_aspect > 0 and not aspect_ratio > dense_min_aspect:
        return max_image_tiles
    if dense_max_aspect > 0 and aspect_ratio > dense_max_aspect:
        return max_image_tiles
    if dense_max_scale > 0:
        num_columns, _ = get_optimal_tiled_canvas(
            original_image_size, target_tile_size, min_image_tiles, max_image_tiles
        )
        if not num_columns * target_tile_size[1] / original_width < dense_max_scale:
            return max_image_tiles
    return dense_max_patches


def get_page_max_patches(
    height: int,
    width: int,
    tile_size: int = DEFAULT_IMAGE_SIZE,
    min_patches: int = DEFAULT_MIN_PATCHES,
    max_patches: int = DEFAULT_MAX_PATCHES,
    dense_max_patches: int = DEFAULT_DENSE_MAX_PATCHES,
    dense_max_scale: float = DEFAULT_DENSE_MAX_SCALE,
    dense_min_aspect: float = DEFAULT_DENSE_MIN_ASPECT,
    dense_max_aspect: float = DEFAULT_DENSE_MAX_ASPECT,
) -> int:
    return get_tile_budget(
        (height, width),
        (tile_size, tile_size),
        min_patches,
        max_patches,
        dense_max_patches,
        dense_max_scale,
        dense_min_aspect,
        dense_max_aspect,
    )


def get_page_tile_grid(
    height: int,
    width: int,
    tile_size: int = DEFAULT_IMAGE_SIZE,
    min_patches: int = DEFAULT_MIN_PATCHES,
    max_patches: int = DEFAULT_MAX_PATCHES,
    dense_max_patches: int = DEFAULT_DENSE_MAX_PATCHES,
    dense_max_scale: float = DEFAULT_DENSE_MAX_SCALE,
    dense_min_aspect: float = DEFAULT_DENSE_MIN_ASPECT,
    dense_max_aspect: float = DEFAULT_DENSE_MAX_ASPECT,
) -> Tuple[int, int]:
    """(num_rows, num_columns) tile grid of a page; an unsplit page is 1x1."""
    budget = get_page_max_patches(
        height,
        width,
        tile_size,
        min_patches,
        max_patches,
        dense_max_patches,
        dense_max_scale,
        dense_min_aspect,
        dense_max_aspect,
    )
    if budget <= 1:
        return 1, 1
    num_columns, num_rows = get_optimal_tiled_canvas(
        (height, width), (tile_size, tile_size), min_patches, budget
    )
    return num_rows, num_columns


def _resize_bicubic(image: torch.Tensor, height: int, width: int) -> torch.Tensor:
    """Bicubic resize matching the torchvision backend used by transformers."""
    if image.shape[-2] == height and image.shape[-1] == width:
        return image
    try:
        from torchvision.transforms.v2 import functional as tvF
        from torchvision.transforms.v2.functional import InterpolationMode

        return tvF.resize(
            image, [height, width], interpolation=InterpolationMode.BICUBIC
        )
    except ImportError:
        return F.interpolate(
            image.unsqueeze(0),
            size=(height, width),
            mode="bicubic",
            antialias=True,
            align_corners=False,
        ).squeeze(0)


class GraniteDoclingImageProcessor:
    """Page tiling, resizing and normalization (torchvision-free port)."""

    def __init__(
        self,
        size: int = DEFAULT_IMAGE_SIZE,
        min_patches: int = DEFAULT_MIN_PATCHES,
        max_patches: int = DEFAULT_MAX_PATCHES,
        dense_max_patches: int = DEFAULT_DENSE_MAX_PATCHES,
        dense_max_scale: float = DEFAULT_DENSE_MAX_SCALE,
        dense_min_aspect: float = DEFAULT_DENSE_MIN_ASPECT,
        dense_max_aspect: float = DEFAULT_DENSE_MAX_ASPECT,
        image_mean: Sequence[float] = OPENAI_CLIP_MEAN,
        image_std: Sequence[float] = OPENAI_CLIP_STD,
    ):
        self.size = size
        self.min_patches = min_patches
        self.max_patches = max_patches
        self.dense_max_patches = dense_max_patches
        self.dense_max_scale = dense_max_scale
        self.dense_min_aspect = dense_min_aspect
        self.dense_max_aspect = dense_max_aspect
        self.image_mean = torch.tensor(image_mean).view(-1, 1, 1)
        self.image_std = torch.tensor(image_std).view(-1, 1, 1)

    def get_tile_grid(self, height: int, width: int) -> Tuple[int, int]:
        return get_page_tile_grid(
            height,
            width,
            self.size,
            self.min_patches,
            self.max_patches,
            self.dense_max_patches,
            self.dense_max_scale,
            self.dense_min_aspect,
            self.dense_max_aspect,
        )

    @staticmethod
    def _to_float_tensor(
        image: Union[Image.Image, torch.Tensor, "object"],
    ) -> torch.Tensor:
        """RGB page tensor in the 0..255 domain (uint8-equivalent values)."""
        import numpy as np

        if isinstance(image, torch.Tensor):
            tensor = image.detach().float().cpu()
            while tensor.dim() > 3:
                tensor = tensor.squeeze(0)
            if tensor.dim() == 3 and tensor.shape[0] not in (1, 3, 4):
                tensor = tensor.permute(2, 0, 1)
            if tensor.max() <= 1.5:
                tensor = tensor * 255.0
        else:
            if not isinstance(image, Image.Image):
                image = Image.fromarray(np.asarray(image))
            image = image.convert("RGB")
            tensor = torch.from_numpy(
                np.asarray(image, dtype="float32").copy()
            ).permute(2, 0, 1)
        if tensor.shape[0] == 1:
            tensor = tensor.repeat(3, 1, 1)
        elif tensor.shape[0] == 4:
            tensor = tensor[:3]
        return tensor

    def preprocess_page(
        self, image: Union[Image.Image, torch.Tensor]
    ) -> Tuple[torch.Tensor, Tuple[int, int]]:
        """Return (tiles [n, 3, size, size], (num_rows, num_cols)) for one page.

        Resizing runs on the uint8 page exactly like the HF pipeline
        (``do_resize`` before ``do_rescale``).
        """
        page = self._to_float_tensor(image)
        original_height, original_width = page.shape[-2:]
        num_rows, num_cols = self.get_tile_grid(original_height, original_width)
        num_blocks = num_rows * num_cols

        page_u8 = page.round().clamp_(0, 255).to(torch.uint8)
        target_height = self.size * num_rows
        target_width = self.size * num_cols
        resized = _resize_bicubic(page_u8, target_height, target_width)

        tiles = []
        for i in range(num_blocks):
            column = i % num_cols
            row = i // num_cols
            tiles.append(
                resized[
                    :,
                    row * self.size : (row + 1) * self.size,
                    column * self.size : (column + 1) * self.size,
                ]
            )
        if num_blocks > 1:
            tiles.append(_resize_bicubic(page_u8, self.size, self.size))

        stacked = torch.stack(tiles).float() / 255.0
        mean = self.image_mean.to(stacked.dtype)
        std = self.image_std.to(stacked.dtype)
        stacked = (stacked - mean) / std
        return stacked, (num_rows, num_cols)


class GraniteDoclingProcessor(ProcessorMixin):
    """Prompt builder + image tiling for Granite Docling.

    Only the tokenizer is loaded through ``ProcessorMixin``; the image pipeline
    is self-contained so it works with transformers versions that do not ship
    ``GraniteDoclingImageProcessor``.
    """

    attributes = ["tokenizer"]
    tokenizer_class = "AutoTokenizer"

    def __init__(
        self,
        tokenizer=None,
        image_seq_len: int = 256,
        chat_template: Optional[str] = None,
        **kwargs,
    ):
        self.fake_image_token = "<fake_token_around_image>"
        self.image_token = (
            tokenizer.image_token if hasattr(tokenizer, "image_token") else "<image>"
        )
        self.global_image_tag = "<global-img>"
        self.image_seq_len = int(image_seq_len)
        self.image_token_id = tokenizer.convert_tokens_to_ids(self.image_token)
        self.fake_image_token_id = tokenizer.convert_tokens_to_ids(
            self.fake_image_token
        )
        self.global_image_tag_id = tokenizer.convert_tokens_to_ids(
            self.global_image_tag
        )
        self.image_processor = GraniteDoclingImageProcessor()
        self._row_col_token_ids = {}
        super().__init__(tokenizer, chat_template=chat_template)

    @classmethod
    def from_pretrained(cls, pretrained_model_name_or_path, *args, **kwargs):
        tokenizer_kwargs = {
            key: kwargs[key]
            for key in ("revision", "trust_remote_code", "use_fast", "token")
            if key in kwargs
        }
        tokenizer = AutoTokenizer.from_pretrained(
            pretrained_model_name_or_path, *args, **tokenizer_kwargs
        )
        image_seq_len = 256
        try:
            cfg_file = cached_file(
                pretrained_model_name_or_path,
                "processor_config.json",
                **{key: kwargs[key] for key in ("revision", "token") if key in kwargs},
            )
            with open(cfg_file, "r", encoding="utf-8") as f:
                image_seq_len = int(json.load(f).get("image_seq_len", image_seq_len))
        except Exception:  # noqa: BLE001 - config file is optional
            pass
        processor = cls(tokenizer=tokenizer, image_seq_len=image_seq_len)
        return processor

    # -- prompt construction ----------------------------------------------

    def _row_col_token_id(self, row: int, col: int) -> int:
        key = (row, col)
        if key not in self._row_col_token_ids:
            token = f"<row_{row}_col_{col}>"
            token_id = self.tokenizer.convert_tokens_to_ids(token)
            if token_id is None or token_id == self.tokenizer.unk_token_id:
                raise ValueError(f"Tokenizer is missing the {token} marker")
            self._row_col_token_ids[key] = token_id
        return self._row_col_token_ids[key]

    def _encode_text(self, text: str) -> List[int]:
        if not text:
            return []
        return self.tokenizer(text, add_special_tokens=False)["input_ids"]

    def _image_prompt_text(self, num_rows: int, num_cols: int) -> str:
        image_tokens = self.image_token * self.image_seq_len
        parts: List[str] = []
        for row in range(1, num_rows + 1):
            for col in range(1, num_cols + 1):
                parts.append(
                    f"{self.fake_image_token}<row_{row}_col_{col}>{image_tokens}"
                )
            parts.append("\n")
        if num_rows * num_cols > 1:
            parts.append(
                f"\n{self.fake_image_token}{self.global_image_tag}"
                f"{image_tokens}{self.fake_image_token}"
            )
        return "".join(parts)

    def _image_prompt_ids(self, num_rows: int, num_cols: int) -> List[int]:
        # Tokenize the image block as one string: BPE merges (e.g. "\n\n") must
        # match the HF processor, which tokenizes the whole prompt at once.
        return self._encode_text(self._image_prompt_text(num_rows, num_cols))

    def _build_input_ids(self, text: str, grids: List[Tuple[int, int]]) -> List[int]:
        parts = text.split(self.image_token)
        if len(parts) - 1 != len(grids):
            raise ValueError(
                f"The prompt has {len(parts) - 1} {self.image_token} placeholder(s) "
                f"but {len(grids)} image(s) were provided"
            )
        ids: List[int] = []
        for index in range(len(parts)):
            ids.extend(self._encode_text(parts[index]))
            if index < len(grids):
                ids.extend(self._image_prompt_ids(*grids[index]))
        return ids

    def _get_num_multimodal_tokens(self, image_sizes=None, **kwargs):
        """Expanded prompt token count per image (transformers helper API)."""
        if image_sizes is None:
            return None
        from types import SimpleNamespace

        num_image_tokens = []
        for height, width in image_sizes:
            num_rows, num_cols = self.image_processor.get_tile_grid(height, width)
            num_image_tokens.append(len(self._image_prompt_ids(num_rows, num_cols)))
        return SimpleNamespace(num_image_tokens=num_image_tokens)

    # -- __call__ ----------------------------------------------------------

    def __call__(
        self,
        images=None,
        text=None,
        return_tensors: Optional[str] = None,
        device: Optional[str] = None,
        **kwargs,
    ) -> BatchFeature:
        if text is None:
            raise ValueError("`text` is required for Granite Docling")
        if isinstance(text, str):
            text = [text]

        image_lists = self._prepare_images_structure(images, text)

        all_ids = []
        all_tiles = []
        all_masks = []
        for sample_text, sample_images in zip(text, image_lists):
            grids = []
            tiles_per_image = []
            for image in sample_images:
                tiles, grid = self.image_processor.preprocess_page(image)
                tiles_per_image.append(tiles)
                grids.append(grid)
            all_ids.append(self._build_input_ids(sample_text, grids))
            if tiles_per_image:
                all_tiles.append(torch.cat(tiles_per_image, dim=0))
                all_masks.append(
                    torch.ones(
                        sum(t.shape[0] for t in tiles_per_image), dtype=torch.bool
                    )
                )

        data = {"input_ids": all_ids}
        if all_tiles:
            max_tiles = max(t.shape[0] for t in all_tiles)
            pixel_values = torch.zeros(
                len(all_tiles), max_tiles, *all_tiles[0].shape[1:]
            )
            pixel_attention_mask = torch.zeros(
                len(all_tiles), max_tiles, dtype=torch.bool
            )
            for index, (tiles, mask) in enumerate(zip(all_tiles, all_masks)):
                pixel_values[index, : tiles.shape[0]] = tiles
                pixel_attention_mask[index, : mask.shape[0]] = mask
            data["pixel_values"] = pixel_values
            data["pixel_attention_mask"] = pixel_attention_mask

        return BatchFeature(data=data, tensor_type=return_tensors)

    def _prepare_images_structure(self, images, text: List[str]) -> List[list]:
        """Idefics3 layout: one list of images per prompt.

        For multi-prompt batches the image list must match the `<image>`
        placeholders exactly; a mismatched total raises instead of leaving a
        silently dropped group for the zip in `__call__`.
        """
        if images is None:
            return [[] for _ in text]
        if isinstance(images, (Image.Image, torch.Tensor)):
            images = [images]
        images = list(images)
        n_images_in_text = [sample.count(self.image_token) for sample in text]
        if len(text) == 1:
            return [images]
        if len(images) != sum(n_images_in_text):
            raise ValueError(
                f"The number of {self.image_token} tokens in each prompt must "
                f"match the number of images passed: found {sum(n_images_in_text)} "
                f"placeholder(s) and {len(images)} image(s)"
            )
        cumulative = [0]
        for count in n_images_in_text:
            cumulative.append(cumulative[-1] + count)
        return [images[cumulative[i] : cumulative[i + 1]] for i in range(len(text))]


__all__ = [
    "GraniteDoclingImageProcessor",
    "GraniteDoclingProcessor",
    "get_page_tile_grid",
    "get_page_max_patches",
]
