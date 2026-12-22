import asyncio
import functools
import logging
import threading
import traceback
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy

import torch
from PIL import Image

from sglang.srt.multimodal import media_io
from sglang.srt.multimodal.media_budget import decoding_admitted_media
from sglang.srt.multimodal.media_errors import media_load_error
from sglang.srt.multimodal.media_io import ImageData, VideoData
from sglang.srt.multimodal.modality import Modality
from sglang.srt.multimodal.multimodal_processor_mixin import (
    MultimodalProcessorMixin,
    _tokenizer_of,
)
from sglang.srt.multimodal.processors.processor_config import MultimodalProcessorConfig
from sglang.srt.multimodal.serving_preprocessing import retry_on_cpu_after_gpu_oom
from sglang.srt.multimodal.token_space_mm_process.expansion import (
    expand_token_placeholders,
)
from sglang.srt.multimodal.token_space_mm_process.process_strategy import (
    TokenSpaceProcessStrategy,
)
from sglang.srt.multimodal.transport.host_copy import clone_host_tensor, copy_to_host
from sglang.srt.utils.video_decoder import VideoDecoderWrapper

logger = logging.getLogger(__name__)


class TokenSpaceProcessor(MultimodalProcessorMixin):
    """Turn caller input_ids and raw media into model inputs with a token-space strategy.

    `process` runs a whole request; `_process_item` and `_build_output` are the
    parts that run on a worker thread with that worker's processor copy.
    Build one with `TokenSpaceProcessor.for_strategy(strategy_class)`.
    """

    strategy_class = None
    _item_feature_cache = None

    @classmethod
    @functools.cache
    def for_strategy(cls, strategy_class):
        return type(
            f"{cls.__name__}[{strategy_class.__name__}]",
            (cls,),
            {"strategy_class": strategy_class},
        )

    def __init__(
        self,
        hf_config,
        processor,
        *,
        processor_config=None,
        worker_thread_device=None,
        item_feature_cache=None,
    ):
        strategy_class = self.strategy_class
        self._worker_thread_device = worker_thread_device
        if processor_config is None:
            processor_config = MultimodalProcessorConfig()
        self._initialize_processor(
            hf_config, processor, processor_config=processor_config
        )
        self.FEATURE_NAMES = sorted(strategy_class.mm_feature_fields)
        self.keep_mm_features_on_device = processor_config.keep_mm_features_on_device
        self.strategy = strategy_class(
            hf_config, processor, mm_process_config=self.mm_process_config
        )
        if item_feature_cache is not None and item_feature_cache.enabled:
            # Only serving has a published runtime config for fingerprinting.
            from sglang.srt.multimodal.cache import build_processor_fingerprint

            self._item_feature_cache = item_feature_cache
            # At most one four-image burst of staging buffers per processor.
            self._cache_copy_slots = threading.BoundedSemaphore(4)
            self._cache_writer = ThreadPoolExecutor(
                max_workers=1, thread_name_prefix="mm-cache-wb"
            )
            image_processor = getattr(processor, "image_processor", None)
            self._image_fingerprint = build_processor_fingerprint(
                processor,
                hf_config,
                extra={
                    "model": getattr(hf_config, "name_or_path", None),
                    "strategy": str(type(self.strategy)),
                    "image_processor": (
                        image_processor.to_dict()
                        if image_processor is not None
                        else None
                    ),
                    "defaults": self.strategy.resolve_media_options(processor)[
                        Modality.IMAGE
                    ],
                    "mm_process_config": self.mm_process_config,
                    "worker_device": str(worker_thread_device),
                },
            )

    def shutdown(self) -> None:
        super().shutdown()
        if self._item_feature_cache is not None:
            # Drain every submitted copy so its waiters and staging slot are released.
            self._cache_writer.shutdown()

    def _worker_thread_initializer(self):
        # Media decodes and preprocesses on device "cuda", which a new thread
        # resolves to cuda:0 whatever device the caller's rank selected.
        if self._worker_thread_device is None:
            return None
        return functools.partial(torch.cuda.set_device, self._worker_thread_device)

    async def _run_mm_processor(self, function, **kwargs):
        # Without a worker pool the function runs inline on the caller's thread,
        # where bare "cuda" (e.g. video frame decode) is still cuda:0.
        if (
            self.mm_processor_executor is None
            and self._worker_thread_device is not None
        ):
            with torch.cuda.device(self._worker_thread_device):
                return function(processor=self._processor, **kwargs)
        return await super()._run_mm_processor(function, **kwargs)

    async def process(
        self,
        image_data=None,
        video_data=None,
        audio_data=None,
        *,
        input_ids,
        mm_token_expansion_start_len=0,
        video_metadata=None,
        image_device=None,
        video_device=None,
        gpu_image_decode=None,
        compute_mrope_positions=False,
        package_output=None,
    ):
        """Process media and expand the caller's IDs, like processor(text, media).

        Args:
            image_data, video_data, audio_data: Raw media sources, or None.
            input_ids: The caller's IDs, one placeholder token per media.
            mm_token_expansion_start_len: Length of an already expanded prefix.
            video_metadata: Per-video frame metadata, in video order.
            image_device, video_device: Preprocessing devices; None keeps defaults.
                Videos also decode on CPU when `video_device` is "cpu".
            gpu_image_decode: Image decode mode; None keeps the class default.
            compute_mrope_positions: Also return M-RoPE positions; off for trainers
                such as Megatron Bridge that compute them themselves.
            package_output: Runs on the BatchFeature in the same worker task,
                concurrently with other requests; it may read only state fixed at
                construction and the worker's own `processor` clone.

        Returns:
            The BatchFeature with `mm_modalities` and `mm_spans`, or what
            `package_output` returns for it.
        """
        sources = (image_data, video_data, audio_data)
        self._check_media_sources(*sources)
        # shortcut: defer only images until lookup, pending video/audio snapshot policies.
        cache_images = self._item_feature_cache is not None and bool(image_data)
        loaded = await self._load_media_lists(
            None if cache_images else image_data,
            video_data,
            audio_data,
            audio_sample_rate=self.strategy.audio_sample_rate,
            discard_alpha_channel=self.strategy.discard_alpha_channel,
            video_decode_device=video_device,
            gpu_image_decode=gpu_image_decode,
        )
        request_options = dict(image_device=image_device, video_device=video_device)
        if cache_images:
            loaded = (image_data, loaded[1], loaded[2])
        media_items = self._list_media_items(sources, loaded, video_metadata)
        item_features = await self._process_items(
            media_items, request_options, gpu_image_decode, len(image_data or ())
        )
        return await self._run_mm_processor(
            self._build_output,
            media_items=media_items,
            item_features=item_features,
            input_ids=input_ids,
            mm_token_expansion_start_len=mm_token_expansion_start_len,
            compute_mrope_positions=compute_mrope_positions,
            package_output=package_output,
        )

    def _check_media_sources(self, image_data, video_data, audio_data):
        sources = {
            "image_data": image_data,
            "video_data": video_data,
            "audio_data": audio_data,
        }
        self.validate_mm_data(**sources)
        for name, data_list in sources.items():
            # Their input_ids were already expanded by an HF processor.
            if any(self._is_preprocessed_input(data) for data in data_list or ()):
                raise ValueError(
                    f"{name}: token-space processing does not accept processor_output "
                    "or precomputed_embedding inputs; pass raw media instead"
                )

    @staticmethod
    def _list_media_items(sources, loaded, video_metadata):
        """Items in modality order. Images awaiting lookup still carry their source."""
        media_items = []
        modalities = (Modality.IMAGE, Modality.VIDEO, Modality.AUDIO)
        for modality, data_list, items in zip(modalities, sources, loaded):
            for index, (source, item) in enumerate(zip(data_list or (), items)):
                if isinstance(source, (ImageData, VideoData)):
                    preprocess_kwargs = source.preprocess_kwargs or {}
                elif isinstance(source, dict):
                    preprocess_kwargs = source.get("preprocess_kwargs") or {}
                else:
                    preprocess_kwargs = {}
                item_kwargs = {}
                if modality == Modality.VIDEO and video_metadata is not None:
                    item_kwargs["video_metadata"] = video_metadata[index]
                media_items.append((modality, item, preprocess_kwargs, item_kwargs))
        return media_items

    async def _process_items(
        self, media_items, request_options, gpu_image_decode, image_count
    ):
        """One worker task per item; decoders are closed once every task has finished."""
        tasks = (
            asyncio.shield(
                self._item_feature_cache.create_background_task(
                    self._process_cached_image(
                        item, request_options, gpu_image_decode, image_count
                    )
                )
            )
            if self._item_feature_cache is not None and modality == Modality.IMAGE
            else self._run_mm_processor(
                self._process_item,
                modality=modality,
                item=item,
                preprocess_kwargs=preprocess_kwargs,
                request_options=request_options,
                item_kwargs=item_kwargs,
            )
            for modality, item, preprocess_kwargs, item_kwargs in media_items
        )
        try:
            item_features = await asyncio.gather(*tasks, return_exceptions=True)
        finally:
            for _, item, _, _ in media_items:
                if isinstance(item, VideoDecoderWrapper):
                    # One failed close must not leak the rest or hide the request's error.
                    try:
                        item.close()
                    except Exception:
                        logger.warning("Failed to close a video decoder", exc_info=True)
        failures = [f for f in item_features if isinstance(f, BaseException)]
        for failure in failures:
            # A failed item's GPU tensors can sit in a reference cycle through its
            # traceback (a decode thread's future holds its own), which only a
            # full gc collection would free; drop the frames' locals now.
            traceback.clear_frames(failure.__traceback__)
        if failures:
            for failure in failures[1:]:
                logger.warning("Another media item also failed", exc_info=failure)
            raise failures[0]
        return item_features

    @classmethod
    def _snapshot_image(cls, source):
        from sglang.srt.multimodal.cache import snapshot_media

        data = source.url if isinstance(source, ImageData) else source
        try:
            if isinstance(data, str):
                # Preserve the loader's path/URL policy and charge every request.
                data = media_io.get_image_bytes(data)
                with decoding_admitted_media(data):
                    return snapshot_media(data)
            if isinstance(data, Image.Image) and cls.apply_exif_orientation:
                # PIL snapshots hash pixels, not the EXIF orientation tag.
                data = media_io._apply_exif_orientation(data)
            if not isinstance(data, (bytes, Image.Image)):
                raise ValueError("Invalid image")
            return snapshot_media(data)
        except media_io.CLIENT_MEDIA_EXCEPTIONS as exc:
            error, cause = media_load_error(ValueError, Modality.IMAGE, source, exc)
        except Exception as exc:
            error, cause = media_load_error(RuntimeError, Modality.IMAGE, source, exc)
        raise error from cause

    def _image_key(self, snapshot, options, request_options, gpu_image_decode):
        from sglang.srt.multimodal.cache import build_artifact_key

        device = request_options["image_device"]
        return build_artifact_key(
            snapshot.content_digest,
            modality="image",
            processor_fingerprint=self._image_fingerprint,
            preprocess_kwargs={
                "source": snapshot.source,
                "options": options,
                "image_config": self.strategy.image_config,
                "backend": self.image_processor_backend,
                "device": str(device) if isinstance(device, torch.device) else device,
                "dtype": self._pixel_values_dtype,
                "host": self._features_go_to_host,
                "decode": gpu_image_decode,
                "exif": self.apply_exif_orientation,
                "discard_alpha": self.strategy.discard_alpha_channel,
                "smart_rgb": self.smart_rgb_conversion,
            },
        )

    async def _process_cached_image(
        self, source, request_options, gpu_image_decode, image_count
    ):
        from sglang.srt.multimodal.cache import (
            CacheLookup,
            CacheMiss,
            media_preprocess_kwargs,
        )

        cache = self._item_feature_cache
        options = deepcopy(media_preprocess_kwargs(source, defaults={"detail": "auto"}))
        if gpu_image_decode is None:
            gpu_image_decode = self.gpu_image_decode
        claim = None
        decode_fallback = False

        def load():
            nonlocal claim, decode_fallback
            snapshot = self._snapshot_image(source)
            key = self._image_key(snapshot, options, request_options, gpu_image_decode)
            (claim,) = cache.lookup_or_claim_many([key])
            if isinstance(claim, CacheLookup) or not claim.should_compute:
                return None
            with decoding_admitted_media(snapshot.data):
                image = self._load_single_item(
                    snapshot.data,
                    Modality.IMAGE,
                    discard_alpha_channel=self.strategy.discard_alpha_channel,
                    gpu_image_decode=gpu_image_decode,
                )
            # PIL and GPU JPEG decoders can produce different pixels.
            decode_fallback = (
                isinstance(image, Image.Image)
                and isinstance(snapshot.data, bytes)
                and (self.apply_exif_orientation or gpu_image_decode == "nvjpeg_fancy")
                and media_io.is_jpeg_with_cuda(snapshot.data, gpu_image_decode)
            )
            return image

        def process(*, processor, image):
            nonlocal claim
            features = self._process_item(
                modality=Modality.IMAGE,
                item=image,
                processor=processor,
                preprocess_kwargs=options.get("preprocess_kwargs", {}),
                request_options=request_options,
                item_kwargs={},
                image_claim=claim,
                image_count=image_count,
                retain=not decode_fallback,
            )
            claim = None  # Already published or handed to the copy worker.
            return features

        def restore(*, processor, stored):
            def restore_tensor(value, device):
                return retry_on_cpu_after_gpu_oom(
                    lambda: value.to(device, copy=True),
                    lambda: clone_host_tensor(value),
                    device=device,
                    what="Cached image restore",
                )

            return {
                name: restore_tensor(value, device)
                if device is not None
                else deepcopy(value)
                for name, (value, device) in stored.items()
            }

        try:
            image = await self.io_executor.run_to_completion(load)
            if isinstance(claim, CacheLookup):
                stored = claim.value
            elif not claim.should_compute:
                stored = await cache.wait_for_miss(claim)
            else:
                return await self._run_mm_processor(process, image=image)
            return await self._run_mm_processor(restore, stored=stored)
        except BaseException as exc:
            if isinstance(claim, CacheMiss) and claim.should_compute:
                cache.fail_miss(claim, exc)
            raise

    def _publish_image(self, claim, features, image_count, *, retain=True):
        cache = self._item_feature_cache
        if not retain and cache.abandon_if_unwaited(claim):
            return
        pixels = features.get("pixel_values")
        if (
            retain
            and isinstance(pixels, torch.Tensor)
            and pixels.is_cuda
            and pixels.nbytes <= 32 << 20
            and self._stage_pixels(claim, features, image_count)
        ):
            return
        stored = self._store_features(features, image_count)
        cache.complete_miss(claim, stored, retain=retain)

    def _store_features(self, features, image_count, *, skip_pixels=False):
        # Default multi-image merge uses torch.cat, so the request never sees
        # the per-image tensors. A single-image merge returns the inputs.
        concatenated = (
            image_count > 1
            and type(self.strategy).merge_media is TokenSpaceProcessStrategy.merge_media
            and type(self.strategy).merge_image_features
            is TokenSpaceProcessStrategy.merge_image_features
        )
        stored = {}
        for name, value in features.items():
            if skip_pixels and name == "pixel_values":
                continue
            if not isinstance(value, torch.Tensor):
                stored[name] = deepcopy(value), None
                continue
            tensor = value.detach()
            if tensor.device.type == "cpu":
                if (
                    not concatenated
                    or tensor.untyped_storage().nbytes() != tensor.nbytes
                ):
                    tensor = clone_host_tensor(tensor)
            else:
                tensor = copy_to_host(tensor)
            stored[name] = tensor, value.device
        return stored

    def _stage_pixels(self, claim, features, image_count):
        cache = self._item_feature_cache
        # shortcut: shed unshared fills at 4 x 32 MiB saturation, revisit if repeats suffer.
        if not self._cache_copy_slots.acquire(False):
            return cache.abandon_if_unwaited(claim)
        pixels = features["pixel_values"]
        device = pixels.device

        # Capture only the device and host data, never the source CUDA tensors.
        def finish():
            try:
                ready.synchronize()
                stored["pixel_values"] = clone_host_tensor(stage), device
                cache.complete_miss(claim, stored)
            except BaseException as exc:
                cache.fail_miss(claim, exc)
            finally:
                self._cache_copy_slots.release()

        try:
            stage = torch.empty_like(pixels, device="cpu", pin_memory=True)
        except RuntimeError:
            self._cache_copy_slots.release()
            return False
        except BaseException:
            self._cache_copy_slots.release()
            raise
        try:
            stored = self._store_features(features, image_count, skip_pixels=True)
            # Order the read before any downstream writes on the producer
            # stream. Only the copy worker waits for DMA, never the event loop.
            stage.copy_(pixels.detach(), non_blocking=True)
            ready = torch.cuda.current_stream(device).record_event()
            self._cache_writer.submit(finish)
        except BaseException:
            self._cache_copy_slots.release()
            raise
        return True

    def _process_item(
        self,
        *,
        modality: Modality,
        item,
        preprocess_kwargs,
        request_options,
        item_kwargs,
        processor,
        image_claim=None,
        image_count=1,
        retain=True,
    ):
        # On a worker thread `processor` is its own clone; see TokenSpaceProcessStrategy.
        options = {
            **self.strategy.resolve_media_options(processor, **request_options)[
                modality
            ],
            **item_kwargs,
        }
        # The CUDA memory pool is thread-local, so each worker wraps its own item.
        with self._temporary_fast_processor_cuda_pool(options.get("device")):
            features = self.strategy.process_item(
                modality,
                item,
                processor,
                preprocess_kwargs,
                features_to_host=self._features_go_to_host,
                pixel_values_dtype=self._pixel_values_dtype,
                **options,
            )
            # Check before the normal host transfer hides a CPU retry.
            if (
                image_claim is not None
                and isinstance(features.get("pixel_values"), torch.Tensor)
                and features["pixel_values"].device.type == "cpu"
            ):
                device = preprocess_kwargs.get("device", options.get("device"))
                if device is not None and torch.device(device).type != "cpu":
                    retain = False
            self._move_processor_output_to_cpu(features)
        if image_claim is not None:
            self._publish_image(image_claim, features, image_count, retain=retain)
        return features

    def _build_output(
        self,
        *,
        media_items,
        item_features,
        input_ids,
        mm_token_expansion_start_len,
        compute_mrope_positions,
        processor,
        package_output=None,
    ):
        # On a worker thread `processor` is its own clone; see TokenSpaceProcessStrategy.
        media_features = self.strategy.merge_media(media_items, item_features)
        tokenizer = _tokenizer_of(processor)
        mm_token_expansion_spec = self.strategy.get_mm_token_expansion_spec(
            media_features,
            encode_expansion_text=functools.partial(
                tokenizer.encode, add_special_tokens=False
            ),
        )
        expanded_input_ids = expand_token_placeholders(
            input_ids, mm_token_expansion_spec, mm_token_expansion_start_len
        )
        mm_spans = self.strategy.locate_media(
            expanded_input_ids, media_items, mm_token_expansion_spec
        )
        output = self.strategy.build_processor_output(
            media_features, expanded_input_ids, processor=processor
        )
        # Where each media's tower output goes, aligned with media_items.
        output["mm_modalities"] = [modality for modality, *_ in media_items]
        output["mm_spans"] = mm_spans
        if compute_mrope_positions:
            mrope_positions, mrope_position_delta = (
                self.strategy.compute_mrope_positions(output)
            )
            if mrope_positions is not None:
                output["mrope_positions"] = mrope_positions
                output["mrope_position_delta"] = mrope_position_delta
        return output if package_output is None else package_output(output)
