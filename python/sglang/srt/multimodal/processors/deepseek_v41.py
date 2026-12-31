"""DeepSeek-V4.1 image preprocessing, preserving raw token IDs for Engram."""

import asyncio
import logging
from collections.abc import Mapping
from functools import partial
from typing import Optional

import msgspec
import numpy as np
import torch

from sglang.srt.environ import envs
from sglang.srt.managers.req_types import MultimodalDataItem, MultimodalProcessorOutput
from sglang.srt.models.deepseek_v4 import DeepseekV4ForCausalLM
from sglang.srt.multimodal.cache import (
    derive_artifact_feature_hash,
    resolve_multimodal_item_hash,
)
from sglang.srt.multimodal.cache.identity import next_uncached_identity
from sglang.srt.multimodal.deepseek_v41_image_processing import (
    GPU_PLAN_KEY,
    PACKED_PATCHES_KEY,
    image_token_types,
    num_image_tokens,
    patchify_image,
    patchify_image_rust,
    prepare_image_gpu,
    unpack_patches,
)
from sglang.srt.multimodal.media_artifacts import (
    MediaArtifactCacheMixin,
    MediaArtifactInput,
)
from sglang.srt.multimodal.media_io import ImageData
from sglang.srt.multimodal.modality import Modality, MultimodalInputFormat
from sglang.srt.multimodal.processors.base_processor import (
    BaseMultimodalProcessor,
    MultimodalSpecialTokens,
)
from sglang.srt.runtime_context import get_mm
from sglang.srt.rust_extensions import load_rust_extension

logger = logging.getLogger(__name__)


def _pack_patches(patches: torch.Tensor) -> Optional[torch.Tensor]:
    """Patches normalized from uint8 take one of 256 bf16 values, so the uint8
    is a lossless copy at half the bytes; None if any value is not one of them."""
    if patches.dtype != torch.bfloat16:
        return None
    packed = patches.float().add_(1).mul_(127.5).round_().to(torch.uint8)
    if not torch.equal(unpack_patches(packed, patches.dtype), patches):
        return None
    return packed


_PRECOMPUTED_RESERVED_KEYS = frozenset(
    {
        "precomputed_embeddings",
        "format",
        "modality",
        "offsets",
        "hash",
        "pad_value",
        "identity",
        "num_tokens",
        "image_grid_thw",
        "grid_thw",
    }
)


def _is_precomputed_image_input(item) -> bool:
    if not isinstance(item, Mapping):
        return False
    if "precomputed_embeddings" in item:
        return True
    fmt = item.get("format")
    return fmt in (
        MultimodalInputFormat.PRECOMPUTED_EMBEDDING,
        MultimodalInputFormat.PRECOMPUTED_EMBEDDING.value,
        MultimodalInputFormat.PROCESSOR_OUTPUT,
        MultimodalInputFormat.PROCESSOR_OUTPUT.value,
    )


def _iter_grid_entries(img_grid_thw) -> list:
    if isinstance(img_grid_thw, torch.Tensor):
        tensor = img_grid_thw.detach().cpu()
        return [tensor] if tensor.ndim == 1 else list(tensor)
    if isinstance(img_grid_thw, np.ndarray):
        return [img_grid_thw] if img_grid_thw.ndim == 1 else list(img_grid_thw)
    return list(img_grid_thw)


def _parse_dsv41_grid(grid, downsample_ratio: int) -> tuple[int, int, int]:
    if isinstance(grid, torch.Tensor):
        vals = grid.detach().cpu().reshape(-1).tolist()
    elif isinstance(grid, np.ndarray):
        vals = grid.reshape(-1).tolist()
    else:
        vals = np.asarray(grid).reshape(-1).tolist()
    if len(vals) not in (2, 3):
        raise ValueError(
            f"Invalid DeepSeek-V4.1 image grid {vals}; expected [h, w] or [t, h, w]"
        )
    h, w = int(vals[-2]), int(vals[-1])
    lh = (h + downsample_ratio - 1) // downsample_ratio
    lw = (w + downsample_ratio - 1) // downsample_ratio
    return h, w, num_image_tokens(lh, lw)


def _resolve_image_spans(
    ids: list[int], image_token_id: int, counts: list[int]
) -> tuple[list[int], list[tuple[int, int]]]:
    """Resolve image offsets for both unexpanded (EPD) and pre-expanded (TEPD) prompts."""
    num_placeholders = ids.count(image_token_id)
    if not counts:
        if num_placeholders != 0:
            raise ValueError(
                f"Prompt has {num_placeholders} image placeholders but 0 images were provided"
            )
        return list(ids), []
    if any(count <= 0 for count in counts):
        raise ValueError(f"Image token counts must be positive, got {counts}")

    if num_placeholders == len(counts):
        tokens: list[int] = []
        offsets: list[tuple[int, int]] = []
        img_idx = 0
        for token in ids:
            if token != image_token_id:
                tokens.append(token)
                continue
            count = counts[img_idx]
            start = len(tokens)
            tokens.extend([image_token_id] * count)
            offsets.append((start, start + count - 1))
            img_idx += 1
        return tokens, offsets

    expected_expanded = sum(counts)
    if num_placeholders == expected_expanded:
        tokens = list(ids)
        offsets = []
        pos = 0
        img_idx = 0
        n_ids = len(tokens)
        while pos < n_ids:
            if tokens[pos] != image_token_id:
                pos += 1
                continue
            if img_idx >= len(counts):
                raise ValueError("More pre-expanded image spans than image entries")
            count = counts[img_idx]
            end = pos + count
            if end > n_ids or any(t != image_token_id for t in tokens[pos:end]):
                raise ValueError(
                    f"Pre-expanded image span {img_idx} at offset {pos} "
                    f"does not have {count} contiguous image tokens"
                )
            offsets.append((pos, end - 1))
            pos = end
            img_idx += 1
        if img_idx != len(counts):
            raise ValueError(
                f"Found {img_idx} pre-expanded image spans for {len(counts)} images"
            )
        return tokens, offsets

    raise ValueError(
        f"Prompt has {num_placeholders} image tokens, expected {len(counts)} "
        f"(unexpanded) or {expected_expanded} (pre-expanded)"
    )


class DeepseekV41ImageArtifact(msgspec.Struct, frozen=True):
    """One image's prompt-independent preprocessing output.

    ``feature`` is the bf16 ``[n_vit_h * n_vit_w, 3, p, p]`` patch tensor, a
    uint8 packed patch tensor unpacked on the GPU (``packed``), or with the GPU
    backend the uint8 CHW source pixels that ``plan`` resizes on the GPU.
    """

    content_digest: str
    artifact_key: str
    # Derived from artifact_key, which fixes the patches: the bytes digest and
    # every setting that changes preprocessing.
    feature_hash: int
    feature: torch.Tensor
    n_vit_h: int
    n_vit_w: int
    n_llm_h: int
    n_llm_w: int
    plan: Optional[dict] = None
    # host copy of a device-kept feature, set only for retained inputs
    cache_feature: Optional[torch.Tensor] = None

    @property
    def has_feature(self) -> bool:
        return True

    @property
    def packed(self) -> bool:
        return self.plan is None and self.feature.dtype == torch.uint8

    def cache_value(self) -> Optional["DeepseekV41ImageArtifact"]:
        if self.cache_feature is not None:
            return msgspec.structs.replace(
                self, feature=self.cache_feature, cache_feature=None
            )
        return self if self.feature.device.type == "cpu" else None

    def cache_size_items(self) -> tuple:
        return (
            self.content_digest,
            self.artifact_key,
            self.feature_hash,
            self.feature,
            self.plan,
        )


class DeepseekV41ImageProcessor(MediaArtifactCacheMixin, BaseMultimodalProcessor):
    models = [DeepseekV4ForCausalLM]
    preserve_processor_input_ids = True
    prefer_tokenized_input = True
    gpu_image_decode = False
    artifact_modality = Modality.IMAGE

    def __init__(self, hf_config, server_args, _processor, *args, **kwargs):
        self.preprocess_backend = "cpu"
        self.cpu_patchify = patchify_image
        backend = get_mm().image_processor_backend
        if backend == "pil":
            self.preprocess_backend = "cpu"
        elif envs.SGLANG_ENCODER_IMAGE_PROCESSOR_USE_GPU.get():
            self.preprocess_backend = "gpu"
        elif backend == "auto":
            # Resolved before super().__init__(), which fingerprints the backend;
            # a load failure falls back to PIL, later image errors do not.
            try:
                extension = load_rust_extension(
                    "sglang.srt.rust_extensions._multimodal"
                )
                resize_patchify = extension.dsv41.resize_patchify
            except (ImportError, OSError, RuntimeError, AttributeError) as error:
                logger.warning(
                    "V4.1 Rust image processor unavailable; using PIL: %s", error
                )
            else:
                self.preprocess_backend = "rust"
                self.cpu_patchify = partial(
                    patchify_image_rust, resize_patchify=resize_patchify
                )
        super().__init__(hf_config, server_args, _processor, *args, **kwargs)
        self.image_token_id = hf_config.image_token_id
        self.mm_tokens = MultimodalSpecialTokens(
            image_token=_processor.convert_ids_to_tokens(self.image_token_id),
            image_token_id=self.image_token_id,
        ).build(_processor)

    def preprocess_fingerprint_payload(self):
        payload = super().preprocess_fingerprint_payload()
        payload["dsv41_preprocess_backend"] = self.preprocess_backend
        config = self.hf_config
        # What plan_image_grid reads, in case a class default leaves to_dict().
        payload["dsv41_vision"] = [
            config.vision_patch_size,
            config.vision_downsample_ratio,
            config.vision_max_n_token,
            config.vision_min_pixels,
            config.vision_max_wh_ratio,
        ]
        return payload

    def _patchify_images(self, images: list) -> list:
        return [self._patchify_image(image) for image in images]

    def _patchify_image(self, image):
        plan = None
        if self.preprocess_backend == "gpu":
            patches, plan, lh, lw = prepare_image_gpu(image, self.hf_config)
            h = plan["height"] // plan["patch_size"]
            w = plan["width"] // plan["patch_size"]
        else:
            patches, h, w, lh, lw = self.cpu_patchify(image, self.hf_config)
        if self.keep_mm_features_on_device:
            # Before the next image is prepared, so one host copy is live at a time.
            patches = patches.to(torch.device("cuda", self.server_args.base_gpu_id))
        return patches, plan, h, w, lh, lw

    def _tokenize_prompt(self, prompt) -> list[int]:
        if isinstance(prompt, list):
            return list(prompt)
        if isinstance(prompt, torch.Tensor):
            return prompt.flatten().tolist()
        return self._processor.encode(prompt)

    def get_mm_data(self, prompt, embeddings, **kwargs):
        ids = self._tokenize_prompt(prompt)
        img_grid_thw = kwargs.get("img_grid_thw")
        image_embeddings = (
            embeddings.get(Modality.IMAGE) if embeddings is not None else None
        )
        downsample_ratio = self.hf_config.vision_downsample_ratio

        if img_grid_thw is not None:
            parsed = [
                _parse_dsv41_grid(grid, downsample_ratio)
                for grid in _iter_grid_entries(img_grid_thw)
            ]
            counts = [count for _, _, count in parsed]
            metadata_list = [{"n_vit_h": h, "n_vit_w": w} for h, w, _ in parsed]
        elif isinstance(image_embeddings, (list, tuple)):
            counts = [int(torch.as_tensor(emb).shape[0]) for emb in image_embeddings]
            metadata_list = [{} for _ in counts]
        elif image_embeddings is None:
            counts = []
            metadata_list = []
        else:
            raise ValueError(
                "DeepseekV41ImageProcessor.get_mm_data requires img_grid_thw "
                "for concatenated image embeddings"
            )

        if not counts:
            per_image_embeddings = []
        elif isinstance(image_embeddings, torch.Tensor):
            total_tokens = sum(counts)
            if image_embeddings.shape[0] != total_tokens:
                raise ValueError(
                    f"Received {image_embeddings.shape[0]} image embedding rows, "
                    f"expected {total_tokens} from img_grid_thw"
                )
            per_image_embeddings = []
            row = 0
            for count in counts:
                per_image_embeddings.append(image_embeddings[row : row + count])
                row += count
        elif isinstance(image_embeddings, (list, tuple)):
            if len(image_embeddings) != len(counts):
                raise ValueError(
                    f"Received {len(image_embeddings)} image embedding tensors "
                    f"for {len(counts)} grids"
                )
            per_image_embeddings = []
            for emb, count in zip(image_embeddings, counts):
                tensor = emb if isinstance(emb, torch.Tensor) else torch.as_tensor(emb)
                if tensor.shape[0] != count:
                    raise ValueError(
                        f"Image embedding length {tensor.shape[0]} does not match "
                        f"expected token count {count}"
                    )
                per_image_embeddings.append(tensor)
        else:
            raise ValueError(
                "DeepseekV41ImageProcessor.get_mm_data requires image embeddings "
                f"for {len(counts)} grids"
            )

        tokens, offsets = _resolve_image_spans(ids, self.image_token_id, counts)
        items = [
            MultimodalDataItem(
                modality=Modality.IMAGE,
                offsets=[offset],
                precomputed_embeddings=emb,
                model_specific_data=metadata,
            )
            for offset, emb, metadata in zip(
                offsets, per_image_embeddings, metadata_list
            )
        ]
        return MultimodalProcessorOutput(
            input_ids=tokens,
            mm_items=items,
            im_token_id=self.image_token_id,
        )

    def _process_precomputed_images(
        self, ids: list[int], image_data
    ) -> MultimodalProcessorOutput:
        if not all(_is_precomputed_image_input(entry) for entry in image_data):
            raise ValueError(
                "Cannot mix raw image inputs and precomputed embeddings in one request"
            )
        downsample_ratio = self.hf_config.vision_downsample_ratio
        counts: list[int] = []
        parsed_entries = []
        for entry in image_data:
            raw_emb = entry.get("precomputed_embeddings")
            emb = (
                None
                if raw_emb is None
                else (
                    raw_emb
                    if isinstance(raw_emb, torch.Tensor)
                    else torch.as_tensor(raw_emb)
                )
            )
            metadata = {
                k: v for k, v in entry.items() if k not in _PRECOMPUTED_RESERVED_KEYS
            }
            grid_count = None
            if entry.get("n_vit_h") is not None and entry.get("n_vit_w") is not None:
                h, w, grid_count = _parse_dsv41_grid(
                    (entry["n_vit_h"], entry["n_vit_w"]), downsample_ratio
                )
                metadata["n_vit_h"] = h
                metadata["n_vit_w"] = w
            else:
                grid = entry.get("image_grid_thw")
                if grid is None:
                    grid = entry.get("grid_thw")
                if grid is not None:
                    h, w, grid_count = _parse_dsv41_grid(grid, downsample_ratio)
                    metadata["n_vit_h"] = h
                    metadata["n_vit_w"] = w

            if emb is not None:
                count = int(emb.shape[0])
                if grid_count is not None and count != grid_count:
                    raise ValueError(
                        f"Precomputed embedding length {count} does not match "
                        f"grid token count {grid_count}"
                    )
            elif grid_count is not None:
                count = grid_count
            elif entry.get("offsets") is not None:
                count = sum(
                    int(end) - int(start) + 1 for start, end in entry["offsets"]
                )
            elif entry.get("num_tokens") is not None:
                count = int(entry["num_tokens"])
            else:
                raise ValueError(
                    "Precomputed image entry requires precomputed_embeddings, "
                    "grid metadata, offsets, or num_tokens"
                )
            counts.append(count)
            parsed_entries.append((entry, emb, metadata))

        tokens, offsets = _resolve_image_spans(ids, self.image_token_id, counts)
        items = []
        for (entry, emb, metadata), offset in zip(parsed_entries, offsets):
            item = MultimodalDataItem(
                modality=Modality.IMAGE,
                offsets=[offset],
                precomputed_embeddings=emb,
                format=MultimodalInputFormat.PRECOMPUTED_EMBEDDING,
                hash=entry.get("hash"),
                pad_value=entry.get("pad_value"),
                model_specific_data=metadata,
            )
            identity = entry.get("identity")
            if identity is not None:
                item.set_identity(identity)
            items.append(item)
        return MultimodalProcessorOutput(
            input_ids=tokens,
            mm_items=self._prepare_mm_items_for_transport(items),
            im_token_id=self.image_token_id,
        )

    async def process_mm_data_async(
        self, image_data, input_text, request_obj, *args, **kwargs
    ):
        is_tokenized = isinstance(input_text, list)
        ids = input_text if is_tokenized else self._processor.encode(input_text)
        if image_data and any(_is_precomputed_image_input(item) for item in image_data):
            return self._process_precomputed_images(ids, image_data)
        # Count request images before the legacy loader can drop unmatched ones.
        # For tokenized prompts, the IDs distinguish placeholders from literal text.
        num_placeholders = ids.count(self.image_token_id)
        num_images = len(image_data or [])
        if num_placeholders != num_images:
            raise ValueError(
                f"Prompt has {num_placeholders} image placeholders "
                f"but {num_images} image inputs were provided"
            )
        if self._uses_artifact_cache(image_data):
            return await self._process_cached_images(ids, image_data, request_obj)
        if is_tokenized:
            self.validate_mm_data(image_data)
            base = await self.fast_load_mm_data(
                input_text,
                image_data=image_data,
                multimodal_tokens=self.mm_tokens,
                input_ids=ids,
            )
        else:
            base = await self.load_mm_data(
                input_text, image_data=image_data, multimodal_tokens=self.mm_tokens
            )
        if num_placeholders != len(base.images):
            raise ValueError("Image placeholders and images must match")
        # One worker call per request; each await resumes after every ready request.
        patchified = iter(
            await asyncio.to_thread(self._patchify_images, base.images)
            if base.images
            else []
        )
        tokens, items = [], []
        for token in ids:
            if token != self.image_token_id:
                tokens.append(token)
                continue
            patches, plan, h, w, lh, lw = next(patchified)
            metadata = {"n_vit_h": h, "n_vit_w": w}
            if plan is not None:
                metadata[GPU_PLAN_KEY] = plan
            count = len(image_token_types(lh, lw))
            start = len(tokens)
            tokens.extend([self.image_token_id] * count)
            items.append(
                MultimodalDataItem(
                    modality=Modality.IMAGE,
                    feature=patches,
                    offsets=[(start, start + count - 1)],
                    model_specific_data=metadata,
                )
            )
        return MultimodalProcessorOutput(
            input_ids=tokens,
            mm_items=self._prepare_mm_items_for_transport(items),
            im_token_id=self.image_token_id,
        )

    def _patchify(self, image):
        """Return ``(feature, plan, n_vit_h, n_vit_w, n_llm_h, n_llm_w)``."""
        if self.preprocess_backend == "gpu":
            pixels, plan, lh, lw = prepare_image_gpu(image, self.hf_config)
            p = plan["patch_size"]
            return pixels, plan, plan["height"] // p, plan["width"] // p, lh, lw
        patches, h, w, lh, lw = self.cpu_patchify(image, self.hf_config)
        return patches, None, h, w, lh, lw

    def prepare_artifact_batch(
        self, entries: list[MediaArtifactInput]
    ) -> list[DeepseekV41ImageArtifact]:
        device = (
            torch.device("cuda", self.server_args.base_gpu_id)
            if self.keep_mm_features_on_device
            else None
        )
        artifacts = []
        for entry in entries:
            feature, plan, h, w, lh, lw = self._patchify(entry.media)
            cache_feature = None
            if entry.retain and plan is None:
                packed = _pack_patches(feature)
                if packed is not None:
                    # packed uint8 travels directly to the model and is unpacked
                    # on the GPU, avoiding per-hit host allocations and halving SHM
                    feature = packed
            if device is not None:
                if entry.retain:
                    cache_feature = feature
                feature = feature.to(device)
            # omit feature dtype so packed uint8 and unpacked bf16 share one identity
            feature_hash = (
                derive_artifact_feature_hash(
                    entry.artifact_key,
                    modality=entry.modality.name.lower(),
                    metadata=(h, w, lh, lw),
                )
                if entry.artifact_key_binds_content
                else resolve_multimodal_item_hash(
                    feature=(feature, h, w, lh, lw),
                    namespace=entry.artifact_key,
                )
            )
            artifacts.append(
                DeepseekV41ImageArtifact(
                    content_digest=entry.content_digest,
                    artifact_key=entry.artifact_key,
                    feature_hash=feature_hash,
                    feature=feature,
                    n_vit_h=h,
                    n_vit_w=w,
                    n_llm_h=lh,
                    n_llm_w=lw,
                    plan=plan,
                    cache_feature=cache_feature,
                )
            )
        return artifacts

    async def _run_preprocess_and_build_artifact_batch(self, entries):
        # No processor pool here; the Rust resize releases the GIL.
        return await asyncio.to_thread(self._prepare_artifacts, entries)

    def _uses_artifact_cache(self, image_data) -> bool:
        return (
            self.mm_preprocess_cache.enabled
            and bool(image_data)
            and all(isinstance(item, (str, bytes, ImageData)) for item in image_data)
        )

    async def _process_cached_images(self, ids, image_data, request_obj):
        self.validate_mm_data(image_data)
        artifacts = await self.prepare_media_artifacts(
            image_data,
            content_hashes=getattr(request_obj, "mm_content_hashes", None),
        )
        artifact_iter = iter(artifacts)
        tokens, items = [], []
        for token in ids:
            if token != self.image_token_id:
                tokens.append(token)
                continue
            artifact = next(artifact_iter)
            metadata = {"n_vit_h": artifact.n_vit_h, "n_vit_w": artifact.n_vit_w}
            if artifact.plan is not None:
                metadata[GPU_PLAN_KEY] = dict(artifact.plan)
            elif artifact.packed:
                metadata[PACKED_PATCHES_KEY] = True
            count = num_image_tokens(artifact.n_llm_h, artifact.n_llm_w)
            start = len(tokens)
            tokens.extend([self.image_token_id] * count)
            item = MultimodalDataItem(
                modality=Modality.IMAGE,
                feature=artifact.feature,
                offsets=[(start, start + count - 1)],
                model_specific_data=metadata,
            )
            if envs.SGLANG_MM_SKIP_COMPUTE_HASH.get():
                item.set_identity(next_uncached_identity())
            else:
                item.set_identity(artifact.feature_hash.to_bytes(32, "big"))
            items.append(item)
        return MultimodalProcessorOutput(
            input_ids=tokens,
            mm_items=self._prepare_mm_items_for_transport(items),
            im_token_id=self.image_token_id,
        )
