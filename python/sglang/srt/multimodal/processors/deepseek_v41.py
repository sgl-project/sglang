"""DeepSeek-V4.1 image preprocessing, preserving raw token IDs for Engram."""

import asyncio
from typing import Optional

import msgspec
import torch

from sglang.srt.environ import envs
from sglang.srt.managers.io_struct import (
    GenerateReqInput,
    TokenizedGenerateReqInput,
)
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
    prepare_image_gpu,
    resolve_cpu_patchify,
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
from sglang.srt.multimodal.transport.cuda_ipc import (
    DEFER_CUDA_IPC_FEATURE_RECONSTRUCTION_KEY,
)
from sglang.srt.runtime_context import get_mm, get_serving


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
        backend = get_mm().image_processor_backend
        if backend == "pil":
            self.preprocess_backend = "cpu"
        elif envs.SGLANG_ENCODER_IMAGE_PROCESSOR_USE_GPU.get():
            self.preprocess_backend = "gpu"
        elif backend == "auto":
            # Resolved before super().__init__(), which fingerprints the backend;
            # a load failure falls back to PIL, later image errors do not.
            self.preprocess_backend, self.cpu_patchify = resolve_cpu_patchify(backend)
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

    def _defer_cuda_ipc_reconstruction(self, request_obj) -> bool:
        if not (self.keep_mm_features_on_device and get_mm().mm_enable_dp_encoder):
            return False
        # streaming-session forks reject media still held by a transport proxy
        # (duplicate images or embedding-cache hits skip the encoder); regular
        # requests without session_params keep deferred reconstruction
        if (
            get_serving().enable_streaming_session
            and isinstance(request_obj, (GenerateReqInput, TokenizedGenerateReqInput))
            and request_obj.session_params
        ):
            return False
        return True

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
        defer_reconstruction = self._defer_cuda_ipc_reconstruction(request_obj)
        tokens, items = [], []
        for token in ids:
            if token != self.image_token_id:
                tokens.append(token)
                continue
            patches, plan, h, w, lh, lw = next(patchified)
            metadata = {"n_vit_h": h, "n_vit_w": w}
            if plan is not None:
                metadata[GPU_PLAN_KEY] = plan
            if defer_reconstruction:
                metadata[DEFER_CUDA_IPC_FEATURE_RECONSTRUCTION_KEY] = True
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
        if defer_reconstruction:
            # scheduler only honors deferred IPC/VMM reconstruction once hash
            # and pad_value are populated (cuda_vmm wraps outside this method)
            await self.hash_executor.set_pad_values(items)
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
        defer_reconstruction = self._defer_cuda_ipc_reconstruction(request_obj)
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
            if defer_reconstruction:
                metadata[DEFER_CUDA_IPC_FEATURE_RECONSTRUCTION_KEY] = True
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

    @staticmethod
    def _parse_image_grids(img_grid_thw) -> list[tuple[int, int]]:
        if img_grid_thw is None:
            return []
        if not isinstance(img_grid_thw, torch.Tensor):
            raise ValueError(
                f"Unsupported DeepSeek-V4.1 img_grid_thw type: "
                f"{type(img_grid_thw).__name__}"
            )
        if (
            img_grid_thw.dtype == torch.bool
            or img_grid_thw.is_floating_point()
            or img_grid_thw.is_complex()
        ):
            raise ValueError(
                f"Invalid DeepSeek-V4.1 img_grid_thw dtype: {img_grid_thw.dtype}"
            )
        if img_grid_thw.ndim not in (1, 2):
            raise ValueError(
                f"Invalid DeepSeek-V4.1 img_grid_thw shape: {tuple(img_grid_thw.shape)}"
            )
        if img_grid_thw.numel() == 0:
            if img_grid_thw.ndim == 2 and img_grid_thw.shape[1] != 3:
                raise ValueError(
                    f"Invalid DeepSeek-V4.1 img_grid_thw shape: {tuple(img_grid_thw.shape)}"
                )
            return []
        rows = img_grid_thw.unsqueeze(0) if img_grid_thw.ndim == 1 else img_grid_thw
        if rows.shape[1] != 3:
            raise ValueError(
                f"Invalid DeepSeek-V4.1 img_grid_thw shape: {tuple(img_grid_thw.shape)}"
            )

        grids: list[tuple[int, int]] = []
        for t_dim, h, w in rows.tolist():
            if t_dim != 1:
                raise ValueError(
                    f"DeepSeek-V4.1 expects image grid t=1, got {[t_dim, h, w]!r}"
                )
            if h <= 0 or w <= 0:
                raise ValueError(
                    f"Invalid DeepSeek-V4.1 image grid dimensions: {[t_dim, h, w]!r}"
                )
            grids.append((int(h), int(w)))
        return grids

    def get_mm_data(self, prompt, embeddings, **kwargs):
        for key, label in (
            ("video_grid_thw", "video"),
            ("audio_feature_lens", "audio"),
        ):
            meta = kwargs.get(key)
            if meta is not None and (
                meta.numel() > 0 if isinstance(meta, torch.Tensor) else len(meta) > 0
            ):
                raise ValueError(f"DeepSeek-V4.1 does not support {label} inputs")
        for modality in embeddings:
            if modality != Modality.IMAGE:
                raise ValueError(
                    f"DeepSeek-V4.1 does not support {modality.name.lower()} inputs"
                )

        if isinstance(prompt, str):
            ids = self._processor.encode(prompt)
        elif isinstance(prompt, torch.Tensor):
            ids = prompt.flatten().tolist()
        else:
            ids = list(prompt)

        grids = self._parse_image_grids(kwargs.get("img_grid_thw"))
        image_embeddings = embeddings.get(Modality.IMAGE)
        num_placeholders = ids.count(self.image_token_id)

        if not grids:
            if num_placeholders != 0:
                raise ValueError(
                    f"Prompt has {num_placeholders} image placeholders "
                    "but no img_grid_thw metadata was provided"
                )
            if image_embeddings is not None and (
                not isinstance(image_embeddings, torch.Tensor)
                or image_embeddings.ndim == 0
                or image_embeddings.shape[0] != 0
            ):
                raise ValueError(
                    "Received non-empty DeepSeek-V4.1 image embeddings "
                    "without img_grid_thw metadata"
                )
            return MultimodalProcessorOutput(
                input_ids=ids,
                mm_items=[],
                im_token_id=self.image_token_id,
            )

        if not isinstance(image_embeddings, torch.Tensor) or image_embeddings.ndim != 2:
            raise ValueError(
                "DeepSeek-V4.1 precomputed image embeddings must be a 2D tensor"
            )
        if num_placeholders != len(grids):
            raise ValueError(
                f"Prompt has {num_placeholders} image placeholders "
                f"but {len(grids)} image grids were provided"
            )

        r = getattr(self.hf_config, "vision_downsample_ratio", None)
        if isinstance(r, bool) or not isinstance(r, int) or r <= 0:
            raise ValueError(f"Invalid DeepSeek-V4.1 vision_downsample_ratio: {r!r}")
        grid_iter = iter(grids)
        tokens: list[int] = []
        items: list[MultimodalDataItem] = []
        emb_offset = 0
        total_rows = image_embeddings.shape[0]
        for token in ids:
            if token != self.image_token_id:
                tokens.append(token)
                continue
            h, w = next(grid_iter)
            count = num_image_tokens((h + r - 1) // r, (w + r - 1) // r)
            if emb_offset + count > total_rows:
                raise ValueError(
                    "Precomputed DeepSeek-V4.1 image embeddings are shorter than "
                    f"required by img_grid_thw (need at least {emb_offset + count} "
                    f"rows, got {total_rows})"
                )
            start = len(tokens)
            tokens.extend([self.image_token_id] * count)
            items.append(
                MultimodalDataItem(
                    modality=Modality.IMAGE,
                    offsets=[(start, start + count - 1)],
                    precomputed_embeddings=image_embeddings[
                        emb_offset : emb_offset + count
                    ],
                    model_specific_data={"n_vit_h": h, "n_vit_w": w},
                )
            )
            emb_offset += count

        if emb_offset != total_rows:
            raise ValueError(
                "Precomputed DeepSeek-V4.1 image embeddings length mismatch: "
                f"consumed {emb_offset} rows from img_grid_thw, got {total_rows}"
            )

        return MultimodalProcessorOutput(
            input_ids=tokens,
            mm_items=items,
            im_token_id=self.image_token_id,
        )
