"""DeepSeek-V4.1 image preprocessing, preserving raw token IDs for Engram."""

import asyncio
import logging
from functools import partial
from typing import Optional

import msgspec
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
from sglang.srt.multimodal.modality import Modality
from sglang.srt.multimodal.processors.base_processor import (
    BaseMultimodalProcessor,
    MultimodalSpecialTokens,
)
from sglang.srt.runtime_context import get_device, get_mm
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
        self._npu = None
        backend = get_mm().image_processor_backend
        device_resize = (
            backend != "pil" and envs.SGLANG_ENCODER_IMAGE_PROCESSOR_USE_GPU.get()
        )
        is_npu = get_device().device == "npu"
        extension = None
        # NPU resize can fall back to Rust for large downscales.
        if backend == "auto" and (is_npu or not device_resize):
            try:
                extension = load_rust_extension(
                    "sglang.srt.rust_extensions._multimodal"
                )
                resize_patchify = extension.dsv41.resize_patchify
            except (ImportError, OSError, RuntimeError, AttributeError) as error:
                extension = None
                logger.warning(
                    "V4.1 Rust image processor unavailable; using PIL: %s", error
                )

        # Resolve the backend before the base class fingerprints it.
        if is_npu:
            from sglang.srt.hardware_backend.npu.dsv4.vision_preprocess import (
                AscendImagePreprocessor,
            )

            self._npu = AscendImagePreprocessor(extension, device_resize=device_resize)
            self.preprocess_backend = self._npu.backend
            self.uses_media_artifacts_without_cache = self._npu.uses_artifacts
            self.uncached_media_batch_size = self._npu.batch_size
        elif device_resize:
            self.preprocess_backend = "gpu"
        elif extension is not None:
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
        if self._npu is not None and self._npu.decoder_name:
            payload["dsv41_rgb_decoder"] = self._npu.decoder_name
        return payload

    def decode_media_snapshot(self, snapshot, modality):
        if self._npu is not None and modality == Modality.IMAGE:
            pixels = self._npu.decode_snapshot(snapshot.data)
            if pixels is not None:
                return pixels
        return super().decode_media_snapshot(snapshot, modality)

    def _patchify_images(self, images: list) -> list:
        return [self._patchify_image(image) for image in images]

    def _patchify_image(self, image):
        patches, plan, h, w, lh, lw = self._patchify(image)
        if self.keep_mm_features_on_device:
            # Before the next image is prepared, so one host copy is live at a time.
            patches = patches.to(torch.device("cuda", self.server_args.base_gpu_id))
        return patches, plan, h, w, lh, lw

    async def process_mm_data_async(
        self, image_data, input_text, request_obj, *args, **kwargs
    ):
        is_tokenized = isinstance(input_text, list)
        ids = input_text if is_tokenized else self._processor.encode(input_text)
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
        if self._npu is not None:
            return self._npu.patchify(image, self.hf_config)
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
        if self.uses_media_artifacts_without_cache:
            return await self._npu.prepare_batch(entries, self._prepare_artifacts)
        return await asyncio.to_thread(self._prepare_artifacts, entries)

    def _uses_artifact_cache(self, image_data) -> bool:
        return (
            (
                self.mm_preprocess_cache.enabled
                or self.uses_media_artifacts_without_cache
            )
            and bool(image_data)
            and all(isinstance(item, (str, bytes, ImageData)) for item in image_data)
        )

    async def _process_cached_images(self, ids, image_data, request_obj):
        self.validate_mm_data(image_data)
        prepare = (
            self.prepare_media_artifacts
            if self.mm_preprocess_cache.enabled
            else self.prepare_media_artifacts_without_cache
        )
        artifacts = await prepare(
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
