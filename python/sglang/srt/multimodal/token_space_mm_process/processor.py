import asyncio
import functools
import logging
import traceback

import torch

from sglang.srt.multimodal.media_budget import cpu_only_media_tasks, worker_result
from sglang.srt.multimodal.media_io import ImageData, VideoData
from sglang.srt.multimodal.modality import Modality
from sglang.srt.multimodal.multimodal_processor_mixin import (
    MultimodalProcessorMixin,
    _close_video_decoder,
    _tokenizer_of,
)
from sglang.srt.multimodal.processors.processor_config import MultimodalProcessorConfig
from sglang.srt.multimodal.serving_preprocessing import validate_image_merge_size
from sglang.srt.multimodal.token_space_mm_process.expansion import (
    expand_token_placeholders,
)

logger = logging.getLogger(__name__)


class TokenSpaceProcessor(MultimodalProcessorMixin):
    """Turn caller input_ids and raw media into model inputs with a token-space strategy.

    `process` runs a whole request; `_process_item` and `_build_output` are the
    parts that run on a worker thread with that worker's processor copy.
    Build one with `TokenSpaceProcessor.for_strategy(strategy_class)`.
    """

    strategy_class = None
    require_saved_image_merge_size = False
    validate_saved_image_merge_size_at_init = False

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
            media_items, item_features = await self._prepare_media(
                sources,
                video_metadata,
                image_device,
                video_device,
                gpu_image_decode,
                prompt,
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
    ):
        load_kwargs = {} if prompt is None else {"prompt": prompt}
        loaded = await self._load_media_lists(
            *sources,
            audio_sample_rate=self.strategy.audio_sample_rate,
            discard_alpha_channel=self.strategy.discard_alpha_channel,
            video_decode_device=video_device,
            gpu_image_decode=gpu_image_decode,
            **load_kwargs,
        )
        try:
            request_options = dict(image_device=image_device, video_device=video_device)
            media_items = self._list_media_items(sources, loaded, video_metadata)
            return media_items, await self._process_items(media_items, request_options)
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
        """(modality, loaded item, preprocess_kwargs, per-item kwargs), in modality order."""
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

    async def _process_items(self, media_items, request_options):
        """Run one worker task per item and wait for all workers before cleanup."""
        tasks = (
            self._run_mm_processor(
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
        if self.mm_processor_executor is not None and len(media_items) > 1:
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
        return item_features

    def _process_item(
        self,
        *,
        modality: Modality,
        item,
        preprocess_kwargs,
        request_options,
        item_kwargs,
        processor,
    ):
        # On a worker thread `processor` is its own clone; see TokenSpaceProcessStrategy.
        options = {
            **self.strategy.resolve_media_options(processor, **request_options)[
                modality
            ],
            **item_kwargs,
        }
        if modality == Modality.IMAGE and self._spatial_merge_size is not None:
            effective_image_config = (
                {**options, **preprocess_kwargs} if preprocess_kwargs else options
            )
            validate_image_merge_size(
                processor,
                effective_image_config,
                self._spatial_merge_size,
                require_saved_merge_size=False,
            )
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
            return package_output(output)
        if self.strategy.trainer_mm_token_type_ids:
            output["mm_token_type_ids"] = torch.tensor(
                processor.create_mm_token_type_ids([expanded_input_ids]),
                dtype=torch.long,
            )
        return output
