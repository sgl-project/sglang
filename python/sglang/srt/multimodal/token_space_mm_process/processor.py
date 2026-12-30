import asyncio
import functools
import logging
import traceback
from copy import deepcopy

import torch
import transformers
from PIL import Image

from sglang.srt.multimodal import media_io
from sglang.srt.multimodal.media_budget import (
    cpu_only_media_tasks,
    decoding_admitted_media,
    worker_result,
)
from sglang.srt.multimodal.media_errors import media_load_error
from sglang.srt.multimodal.media_io import ImageData, VideoData
from sglang.srt.multimodal.modality import Modality
from sglang.srt.multimodal.multimodal_processor_mixin import (
    MultimodalProcessorMixin,
    _close_video_decoder,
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
from sglang.srt.multimodal.transport.host_copy import clone_host_tensor

logger = logging.getLogger(__name__)


def _portable_options(value, name=""):
    """Ignore rank ordinals in device settings, including per-item overrides."""
    if isinstance(value, torch.device):
        return value.type
    if isinstance(value, dict):
        return {k: _portable_options(v, k) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(_portable_options(v, name) for v in value)
    if isinstance(name, str) and (name == "device" or name.endswith("_device")):
        if type(value) is int:
            return "cuda"
        if isinstance(value, str) and value.partition(":")[2].isdigit():
            return value.partition(":")[0]
    return value


class TokenSpaceProcessor(MultimodalProcessorMixin):
    """Turn caller input_ids and raw media into model inputs with a token-space strategy.

    `process` runs a whole request; `_process_item` and `_build_output` are the
    parts that run on a worker thread with that worker's processor copy.
    Build one with `TokenSpaceProcessor.for_strategy(strategy_class)`.

    An optional `item_feature_cache` stores CPU image feature dicts. It must
    support concurrent `get(key)` (None on a miss) and `store[key] = features`.
    The caller owns its contents and lifetime.
    """

    strategy_class = None
    _item_feature_cache = None

    @classmethod
    @functools.cache
    def for_strategy(cls, strategy_class):
        return type(
            f"{cls.__name__}[{strategy_class.__name__}]",
            (cls,),
            {
                "strategy_class": strategy_class,
                "smart_rgb_conversion": strategy_class.smart_rgb_conversion,
            },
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
        if item_feature_cache is not None:
            from sglang.srt.multimodal.cache.identity import (
                _canonical_json,
                _digest_bytes,
            )
            from sglang.srt.multimodal.token_space_mm_process._image_cache import (
                _ImageCache,
            )

            image_processor = getattr(processor, "image_processor", None)
            defaults = self.strategy.resolve_media_options(processor)[Modality.IMAGE]
            # A trainer has no published runtime config. Version the CPU dict format
            # separately from the downstream serving cache namespace.
            payload = {
                "format": "token-space-image-v1",
                "transformers": transformers.__version__,
                "processor_class": str(type(processor)),
                "model_config": hf_config.to_dict(),
                "model": getattr(hf_config, "name_or_path", None),
                "strategy": str(strategy_class),
                "image_processor_class": str(type(image_processor)),
                "image_processor": image_processor.to_dict()
                if image_processor is not None
                else None,
                "defaults": defaults,
                "mm_process_config": self.mm_process_config,
                "worker_device": worker_thread_device,
            }
            self._image_fingerprint = _digest_bytes(
                _canonical_json(_portable_options(payload))
            )
            self._item_feature_cache = _ImageCache(item_feature_cache)

    def shutdown(self) -> None:
        super().shutdown()
        if self._item_feature_cache is not None:
            # Drain every submitted copy so its waiters and staging slot are released.
            self._item_feature_cache.shutdown()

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
        tokenize_prompt=None,
        mm_token_expansion_start_len=0,
        video_metadata=None,
        image_device=None,
        video_device=None,
        gpu_image_decode=None,
        compute_mrope_positions=False,
        package_output=None,
        cache_salt=None,
    ):
        """Process media and expand the caller's IDs, like processor(text, media).

        Args:
            image_data, video_data, audio_data: Raw media sources, or None.
            input_ids: The caller's IDs, one placeholder token per media.
            tokenize_prompt: When input_ids is None, encode the raw serving
                prompt on an IO worker while preparing the media.
            mm_token_expansion_start_len: Length of an already expanded prefix.
            video_metadata: Per-video frame metadata, in video order.
            image_device, video_device: Preprocessing devices; None keeps defaults.
                Videos also decode on CPU when `video_device` is "cpu".
            gpu_image_decode: Image decode mode; None keeps the class default.
            compute_mrope_positions: Also return M-RoPE positions; off for trainers
                such as Megatron Bridge that compute them themselves.
            package_output: Packages the BatchFeature before adding trainer-only
                fields. Runs in the same worker task, concurrently with other
                requests, and may read only state fixed at construction and the
                worker's own `processor` clone.

        Returns:
            The BatchFeature with `mm_modalities` and `mm_spans`, or what
            `package_output` returns for it.
        """
        sources = (image_data, video_data, audio_data)
        self._check_media_sources(*sources)
        prompt = running = None
        if input_ids is None:
            with cpu_only_media_tasks():
                prompt = self.io_executor.submit(tokenize_prompt)
        try:
            media_items, item_features, image_cache_keys = await self._prepare_media(
                sources,
                video_metadata,
                image_device,
                video_device,
                gpu_image_decode,
                prompt,
                cache_salt=cache_salt,
            )
            if prompt is not None:
                input_ids = await worker_result(prompt)
        except BaseException:
            if prompt is not None and not prompt.cancel():
                if not prompt.done():
                    # A running tokenizer still owns the input and its worker clone.
                    running = asyncio.wrap_future(prompt)
                    while not running.done():
                        try:
                            await asyncio.wait((running,))
                        except asyncio.CancelledError:
                            continue
                    if not running.cancelled():
                        running.exception()
                elif not prompt.cancelled():
                    prompt.exception()
            raise
        finally:
            prompt = running = None
        return await self._run_mm_processor(
            self._build_output,
            media_items=media_items,
            item_features=item_features,
            image_cache_keys=image_cache_keys,
            input_ids=input_ids,
            mm_token_expansion_start_len=mm_token_expansion_start_len,
            compute_mrope_positions=compute_mrope_positions,
            package_output=package_output,
        )

    async def _prepare_media(
        self,
        sources,
        video_metadata,
        image_device,
        video_device,
        gpu_image_decode,
        prompt=None,
        *,
        cache_salt=None,
    ):
        image_data, video_data, audio_data = sources
        # shortcut: defer only images until lookup, pending video/audio snapshot policies.
        cache_images = self._item_feature_cache is not None and bool(image_data)
        load_kwargs = {} if prompt is None else {"prompt": prompt}
        loaded = await self._load_media_lists(
            None if cache_images else image_data,
            video_data,
            audio_data,
            audio_sample_rate=self.strategy.audio_sample_rate,
            discard_alpha_channel=self.strategy.discard_alpha_channel,
            video_decode_device=video_device,
            gpu_image_decode=gpu_image_decode,
            **load_kwargs,
        )
        try:
            request_options = dict(image_device=image_device, video_device=video_device)
            if cache_images:
                loaded = (image_data, loaded[1], loaded[2])
            media_items = self._list_media_items(sources, loaded, video_metadata)
            item_features, image_cache_keys = await self._process_items(
                media_items,
                request_options,
                gpu_image_decode,
                len(image_data or ()),
                cache_salt=cache_salt,
            )
            return media_items, item_features, image_cache_keys
        finally:
            for video in loaded[1]:
                _close_video_decoder(video)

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
        self,
        media_items,
        request_options,
        gpu_image_decode,
        image_count,
        *,
        cache_salt=None,
    ):
        """Run one worker task per item and wait for all workers before cleanup."""
        cache_images = self._item_feature_cache is not None and bool(image_count)
        tasks = (
            self._item_feature_cache.background(
                self._process_cached_image(
                    item,
                    request_options,
                    gpu_image_decode,
                    image_count,
                    cache_salt=cache_salt,
                )
            )
            if cache_images and modality == Modality.IMAGE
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
        # Only independent workers can make progress in parallel. Scheduling
        # inline work as tasks queues it behind every other ready request.
        if (self.mm_processor_executor is not None or cache_images) and len(
            media_items
        ) > 1:
            item_features = await asyncio.gather(*tasks, return_exceptions=True)
        else:
            item_features = []
            for task in tasks:
                try:
                    item_features.append(await task)
                except Exception as exc:
                    item_features.append(exc)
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
        if not cache_images:
            return item_features, None
        unpacked_features = []
        image_cache_keys = []
        for (modality, *_), result in zip(media_items, item_features):
            if modality == Modality.IMAGE:
                features, cache_key = result
                unpacked_features.append(features)
                image_cache_keys.append(cache_key)
            else:
                unpacked_features.append(result)
        return unpacked_features, image_cache_keys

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
            return snapshot_media(
                data, apply_exif_orientation=cls.apply_exif_orientation
            )
        except media_io.CLIENT_MEDIA_EXCEPTIONS as exc:
            error, cause = media_load_error(ValueError, Modality.IMAGE, source, exc)
        except Exception as exc:
            error, cause = media_load_error(RuntimeError, Modality.IMAGE, source, exc)
        raise error from cause

    def _image_key(
        self, snapshot, options, request_options, gpu_image_decode, cache_salt=None
    ):
        from sglang.srt.multimodal.cache import build_artifact_key

        return build_artifact_key(
            snapshot.content_digest,
            modality="image",
            processor_fingerprint=self._image_fingerprint,
            preprocess_kwargs=_portable_options(
                {
                    "source": snapshot.source,
                    "options": options,
                    "image_config": self.strategy.image_config,
                    "backend": self.image_processor_backend,
                    "device": request_options["image_device"],
                    "dtype": self._pixel_values_dtype,
                    "decode": gpu_image_decode,
                    "exif": self.apply_exif_orientation,
                    "discard_alpha": self.strategy.discard_alpha_channel,
                    "smart_rgb": self.smart_rgb_conversion,
                }
            ),
            cache_salt=cache_salt,
        )

    async def _process_cached_image(
        self, source, request_options, gpu_image_decode, image_count, *, cache_salt=None
    ):
        from sglang.srt.multimodal.cache import media_preprocess_kwargs

        cache = self._item_feature_cache
        options = deepcopy(media_preprocess_kwargs(source, defaults={"detail": "auto"}))
        preprocess_kwargs = options.get("preprocess_kwargs", {})
        if gpu_image_decode is None:
            gpu_image_decode = self.gpu_image_decode
        flight = stored = None
        cache_key = None
        owner = False

        def load():
            nonlocal cache_key, flight, owner, stored
            snapshot = self._snapshot_image(source)
            cache_key = self._image_key(
                snapshot, options, request_options, gpu_image_decode, cache_salt
            )
            flight, owner, stored = cache.lookup(cache_key)
            if owner:
                read = cache.read_external(flight)
                if read is not None:
                    return snapshot, read
                return decode(snapshot), None
            return None, None

        def decode(snapshot):
            with decoding_admitted_media(snapshot.data):
                image = self._load_single_item(
                    snapshot.data,
                    Modality.IMAGE,
                    discard_alpha_channel=self.strategy.discard_alpha_channel,
                    gpu_image_decode=gpu_image_decode,
                )
            # PIL and GPU JPEG decoders can produce different pixels.
            flight.retain = not (
                isinstance(image, Image.Image)
                and isinstance(snapshot.data, bytes)
                and (self.apply_exif_orientation or gpu_image_decode == "nvjpeg_fancy")
                and media_io.is_jpeg_with_cuda(snapshot.data, gpu_image_decode)
            )
            return image

        def process(*, processor, image):
            nonlocal owner
            features = self._process_item(
                modality=Modality.IMAGE,
                item=image,
                processor=processor,
                preprocess_kwargs=preprocess_kwargs,
                request_options=request_options,
                item_kwargs={},
                image_claim=flight,
            )
            # Only a default multi-image merge hides all per-image tensors behind cat.
            concatenated = (
                image_count > 1
                and type(self.strategy).merge_media
                is TokenSpaceProcessStrategy.merge_media
                and type(self.strategy).merge_image_features
                is TokenSpaceProcessStrategy.merge_image_features
            )
            write = cache.publish(flight, features, concatenated)
            # Transfer ownership here, even if cancellation discards the worker result.
            owner = False
            return features, write

        def restore(*, processor):
            device = None
            if not self._features_go_to_host:
                resolved = self.strategy.resolve_media_options(
                    processor, **request_options
                )
                device = preprocess_kwargs.get(
                    "device", resolved[Modality.IMAGE].get("device")
                )

            def restore_field(name, value):
                if not isinstance(value, torch.Tensor):
                    return deepcopy(value)
                # Only an active flight can have a transient CPU fallback.
                target = device if name in self.FEATURE_NAMES else None
                if flight is not None and name in flight.devices:
                    actual = flight.devices[name]
                    if actual.type == "cpu" or target is None:
                        target = actual
                if target is None or torch.device(target).type == "cpu":
                    return clone_host_tensor(value)
                return retry_on_cpu_after_gpu_oom(
                    lambda: value.to(target, copy=True),
                    lambda: clone_host_tensor(value),
                    device=target,
                    what="Cached image restore",
                )

            return {name: restore_field(name, value) for name, value in stored.items()}

        try:
            image, read = await self.io_executor.run_to_completion(load)
            if read is not None:
                stored = await asyncio.wrap_future(read)
                if stored is None:
                    image = await self.io_executor.run_to_completion(decode, image)
                else:
                    cache.finish(flight, stored)
                    owner = False
            if owner:
                features, write = await self._run_mm_processor(process, image=image)
                if write is not None:
                    await flight.wait()
                # drop cache_key on PIL/CPU-OOM fallbacks (retain=False) so serving hashes actual pixels
                return features, (cache_key if flight.retain else None)
            if stored is None:
                stored = await flight.wait()
            restored = await self._run_mm_processor(restore)
            retained = True if flight is None else flight.retain
            return restored, (cache_key if retained else None)
        except BaseException as exc:
            if owner:
                cache.finish(flight, error=exc)
            raise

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
                    image_claim.retain = False
            self._move_processor_output_to_cpu(features)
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
        image_cache_keys=None,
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
        output = self.strategy.build_processor_output(
            media_features, expanded_input_ids, processor=processor
        )
        # Where each media's tower output goes, aligned with media_items.
        output["mm_modalities"] = [modality for modality, *_ in media_items]
        output["mm_spans"] = self.strategy.locate_media(
            output["input_ids"].flatten(), media_items, mm_token_expansion_spec
        )
        if compute_mrope_positions:
            mrope_positions, mrope_position_delta = (
                self.strategy.compute_mrope_positions(output)
            )
            if mrope_positions is not None:
                output["mrope_positions"] = mrope_positions
                output["mrope_position_delta"] = mrope_position_delta
        if package_output is not None:
            if image_cache_keys is not None:
                output["_sglang_image_cache_keys"] = image_cache_keys
            return package_output(output)
        if self.strategy.trainer_mm_token_type_ids:
            output["mm_token_type_ids"] = torch.tensor(
                processor.create_mm_token_type_ids([expanded_input_ids]),
                dtype=torch.long,
            )
        return output
