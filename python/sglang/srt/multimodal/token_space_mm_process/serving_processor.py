import functools
import os
from contextlib import asynccontextmanager
from copy import deepcopy
from typing import AsyncIterator, Optional

import torch
from transformers import (
    BaseImageProcessor,
    BatchFeature,
    PreTrainedTokenizerFast,
    ProcessorMixin,
)

from sglang.srt.managers.req_types import (
    MultimodalDataItem,
    MultimodalProcessorOutput,
    set_mm_item_pad_values,
    unpad_mm_input_ids,
)
from sglang.srt.multimodal.cache import (
    MultimodalPreprocessCache,
    build_processor_fingerprint,
    derive_artifact_feature_identity,
)
from sglang.srt.multimodal.cache.identity import should_skip_mm_content_hash
from sglang.srt.multimodal.exact_gpu_image_preprocess import (
    with_exact_gpu_image_preprocess,
)
from sglang.srt.multimodal.modality import Modality
from sglang.srt.multimodal.mrope_rope_index import concat_mm_item_second_per_grid
from sglang.srt.multimodal.multimodal_processor_mixin import (
    _TokenizerGpuRequestGate,
    build_gpu_mm_request_gate,
)
from sglang.srt.multimodal.processors.base_processor import (
    _pixel_values_transport_dtype,
)
from sglang.srt.multimodal.processors.hash_executor import MultimodalHashExecutor
from sglang.srt.multimodal.processors.processor_config import MultimodalProcessorConfig
from sglang.srt.multimodal.serving_preprocessing import (
    apply_npu_image_preprocess_patches,
    fast_image_processor_device,
    preprocessing_competes_with_the_scheduler,
    resolve_auto_mm_processor_worker_num,
    resolve_hf_image_token_counts,
)
from sglang.srt.multimodal.token_space_mm_process.processor import (
    TokenSpaceProcessor,
)
from sglang.srt.multimodal.token_space_mm_process.serving_spec import (
    TokenSpaceServingSpec,
)
from sglang.srt.multimodal.transport.feature_transport import MultimodalFeatureTransport
from sglang.srt.runtime_context import get_exec, get_mm, get_serving
from sglang.srt.utils import is_cuda, is_cuda_alike

# MultimodalProcessorOutput token-ID field -> mm_token_expansion_params key.
_OUTPUT_TOKEN_ID_PARAMS = {
    "im_token_id": "image_token_id",
    "im_start_id": "vision_start_token_id",
    "im_end_id": "vision_end_token_id",
    "slice_start_id": "slice_start_token_id",
    "slice_end_id": "slice_end_token_id",
    "video_token_id": "video_token_id",
    "audio_token_id": "audio_token_id",
    "audio_start_id": "audio_start_token_id",
    "audio_end_id": "audio_end_token_id",
}
# MultimodalProcessorOutput fields copied from the processor output when present.
_OUTPUT_FIELDS = (
    "mrope_positions",
    "mrope_position_delta",
    "vision_position_ids",
    "media_nums_per_sample",
    "visible_frame_counts",
    "token_type_ids",
)


class TokenSpaceSGLangProcessor:
    """Serve a model through its token-space strategy.

    `_core` is the same `TokenSpaceProcessor` a trainer uses; this class
    configures it from the server arguments and packages its BatchFeature for the
    scheduler: items, offsets, hashes, and feature transport. Public members are
    only those sglang reads from a multimodal processor; the rest is private.
    """

    prefer_tokenized_input = True
    generates_input_ids_from_raw_prompt = True
    string_content_media_placeholders: Optional[dict[str, str]] = None
    mm_preprocess_cache: Optional[MultimodalPreprocessCache] = None
    _strategy_class = None
    _serving_spec_class = TokenSpaceServingSpec

    @classmethod
    @functools.cache
    def for_strategy_and_serving_spec(cls, strategy_class, serving_spec_class, /):
        # Positional-only, so every call caches under one key per pair.
        return type(
            f"{cls.__name__}[{strategy_class.__name__}, {serving_spec_class.__name__}]",
            (cls,),
            {
                "_strategy_class": strategy_class,
                "_serving_spec_class": serving_spec_class,
            },
        )

    def __init__(self, hf_config, server_args, _processor, *args, **kwargs):
        strategy_class = self._strategy_class
        self._serving_spec = self._serving_spec_class(hf_config)
        self._server_args = server_args
        mm = get_mm()
        self._video_preprocessing_device = (mm.mm_process_config or {}).get(
            "video_preprocessing_device", self._serving_spec.video_preprocessing_device
        )
        skip_mm_pool = kwargs.get("skip_mm_pool", False)
        self._feature_transport = MultimodalFeatureTransport(
            mm.mm_feature_transport,
            base_gpu_id=server_args.base_gpu_id,
            skip_mm_pool=skip_mm_pool,
        )
        self._disable_fast_image_processor = mm.image_processor_backend == "pil"
        self._rl_on_policy_target = get_exec().deterministic.rl_on_policy_target
        self._mm_preprocessing_device = mm.mm_preprocessing_device
        # nvJPEG and GPU video decode would allocate on the GPU that CPU
        # preprocessing keeps free.
        self._gpu_image_decode = None
        if self._mm_preprocessing_device == "cpu":
            self._gpu_image_decode = False
            if self._video_preprocessing_device is None:
                self._video_preprocessing_device = "cpu"
        processor_config = MultimodalProcessorConfig(
            image_processor_backend=mm.image_processor_backend,
            mm_process_config=mm.mm_process_config,
            # As in legacy: a processor built without the feature pool runs synchronously.
            mm_processor_worker_num=1
            if skip_mm_pool
            else mm.mm_processor_worker_num
            or resolve_auto_mm_processor_worker_num(
                competes_with_the_scheduler=preprocessing_competes_with_the_scheduler(
                    _processor,
                    disable_fast_image_processor=self._disable_fast_image_processor,
                    rl_on_policy_target=self._rl_on_policy_target,
                    mm_preprocessing_device=self._mm_preprocessing_device,
                ),
                declared=None,
            ),
            mm_io_worker_num=mm.mm_io_worker_num
            or int(os.environ.get("SGLANG_IO_WORKERS", 0))
            or self._serving_spec.auto_mm_io_worker_num,
            allowed_media_domains=mm.allowed_media_domains,
            media_url_max_file_size_mb=mm.media_url_max_file_size_mb,
            media_url_timeout=mm.media_url_timeout,
            allow_local_media_files=mm.allow_local_media_files,
            allow_private_media_hosts=mm.allow_private_media_hosts,
            allowed_local_media_paths=mm.allowed_local_media_paths,
            keep_mm_features_on_device=self._feature_transport.keep_mm_features_on_device,
        )
        if (
            is_cuda()
            and not self._disable_fast_image_processor
            and isinstance(_processor, ProcessorMixin)
        ):
            # The same exact copy the legacy processors use, so both routes match.
            _processor = with_exact_gpu_image_preprocess(_processor)
        # The configured CPU budget is shared across tokenizer processes.
        cache_mb = max(mm.mm_preprocess_cache_size_mb or 0, 0)
        workers = max(int(get_serving().tokenizer_worker_num), 1)
        budget = cache_mb * 1024 * 1024 // workers
        self.mm_preprocess_cache = (
            MultimodalPreprocessCache(max_size_bytes=budget) if budget > 0 else None
        )
        self._core = TokenSpaceProcessor.for_strategy(strategy_class)(
            hf_config,
            _processor,
            processor_config=processor_config,
            item_feature_cache=self.mm_preprocess_cache,
            # nvJPEG and GPU video decode use bare "cuda", cuda:0 on a pool thread.
            worker_thread_device=server_args.base_gpu_id if is_cuda_alike() else None,
        )
        # The tokenizer manager sets pad values through it.
        self.hash_executor = MultimodalHashExecutor()
        # Request validation reads the prompt's media markers through it.
        self.mm_tokens = self._serving_spec.build_mm_tokens(_processor)
        self._image_device = self._serving_image_processor_device()
        self._processor_fingerprint = None

    def supports_video_input(self) -> bool:
        return Modality.VIDEO in self._strategy_class.mm_item_fields.values()

    def normalize_chat_messages(self, messages, template_kwargs):
        return self._serving_spec.normalize_chat_messages(
            self._core._processor, messages, template_kwargs
        )

    def bind_model_dtype(self, model_dtype: Optional[torch.dtype]) -> None:
        """Send pixel values in the model dtype where the serving spec opts in."""
        if self._serving_spec.pixel_values_in_model_dtype:
            # The core casts each item before its host copy, as legacy does.
            self._core._pixel_values_dtype = _pixel_values_transport_dtype(model_dtype)

    @property
    def cudaipc_mmfeature_pool(self):
        # None until a feature or an embedding override has allocated the pool.
        return self._feature_transport.cudaipc_mmfeature_pool

    def get_cuda_ipc_pool(self):
        # Shared with PositionalEmbedsTransport; the first call allocates the pool.
        return self._feature_transport.get_cuda_ipc_pool()

    # Adapted from the device choice in sglang.srt.multimodal.processors.base_processor.BaseMultimodalProcessor.process_mm_data.
    def _serving_image_processor_device(self) -> Optional[str]:
        processor = self._core._processor
        if (
            hasattr(processor, "image_processor")
            and isinstance(processor.image_processor, BaseImageProcessor)
            and not self._disable_fast_image_processor
        ):
            device = fast_image_processor_device(
                processor,
                base_gpu_id=self._server_args.base_gpu_id,
                rl_on_policy_target=self._rl_on_policy_target,
                mm_preprocessing_device=self._mm_preprocessing_device,
            )
            if device == "npu":
                apply_npu_image_preprocess_patches(processor)
            return device
        return None

    @functools.cached_property
    def _prompt_tokenizer(self):
        # Clone on the caller thread, only for raw prompts. Processor calls
        # can change padding/truncation on the original fast tokenizer.
        return deepcopy(self._core._tokenizer)

    async def process_mm_data_async(
        self,
        image_data=None,
        input_text="",
        request_obj=None,
        *,
        input_ids=None,
        audio_data=None,
        video_data=None,
        **kwargs,
    ) -> MultimodalProcessorOutput:
        """The processor entry; `input_text` holds the request's input_ids when it has them."""
        if input_ids is None and isinstance(input_text, list):
            input_ids = input_text
        tokenize_prompt = None
        if input_ids is None:
            tokenizer = self._prompt_tokenizer

            def tokenize_prompt():
                # Match TokenizerManager._tokenize_texts for one generation prompt.
                if isinstance(tokenizer, PreTrainedTokenizerFast):
                    return tokenizer([input_text])["input_ids"][0]
                return tokenizer.encode(input_text)

        if video_data is None and request_obj is not None:
            video_data = request_obj.video_data
        if audio_data is None and request_obj is not None:
            audio_data = request_obj.audio_data
        image_device, video_device = self._image_device, None
        # As legacy: a video request preprocesses all its media on the video device.
        if video_data and self._video_preprocessing_device is not None:
            image_device = video_device = self._video_preprocessing_device
        return await self._core.process(
            image_data,
            video_data,
            audio_data,
            input_ids=input_ids,
            tokenize_prompt=tokenize_prompt,
            image_device=image_device,
            video_device=video_device,
            gpu_image_decode=self._gpu_image_decode,
            compute_mrope_positions=True,
            package_output=self._package_output,
        )

    def _package_output(self, output: BatchFeature) -> MultimodalProcessorOutput:
        """Package the token-space output for the scheduler.

        Runs on a processor worker thread, concurrently with other requests. Read
        only state fixed at construction, never `self._core._processor`: that is the
        shared original, and each worker holds its own clone. The shared mutable
        state is the CUDA IPC pool, which locks its own allocations, and the processor
        fingerprint, which every thread builds to the same value.
        """
        image_cache_keys = output.pop("_sglang_image_cache_keys", None)
        input_ids = output["input_ids"].flatten()
        # Offsets are where locate_media put each media, inclusive, in list order.
        offsets = {}
        for modality, spans in zip(output["mm_modalities"], output["mm_spans"]):
            offsets.setdefault(modality, []).extend(
                (start, end - 1) for start, end in spans
            )
        mm_items = self._collect_mm_items(output)
        for item in mm_items:
            item.offsets = offsets[item.modality]
        mm_items = self._serving_spec.split_mm_items(mm_items)
        # derive cached image identities from verified cache keys before falling
        # back to batched feature hashing for uncached/fallback items
        self._bind_cache_namespaces(mm_items)
        preprocess_cache_enabled = self.mm_preprocess_cache is not None
        if image_cache_keys is not None and not should_skip_mm_content_hash(
            preprocess_cache_enabled=preprocess_cache_enabled
        ):
            image_items = [item for item in mm_items if item.is_image()]
            if len(image_items) == len(image_cache_keys):
                for item, cache_key in zip(image_items, image_cache_keys):
                    if cache_key is None:
                        continue
                    item.set_identity(
                        derive_artifact_feature_identity(
                            cache_key,
                            modality="image",
                            metadata=(
                                item.processor_fingerprint,
                                item.model_specific_data,
                            ),
                        )
                    )
        set_mm_item_pad_values(
            mm_items, preprocess_cache_enabled=preprocess_cache_enabled
        )
        mm_items = self._feature_transport.prepare_mm_items_for_transport(mm_items)
        input_ids_list = input_ids.tolist()
        params = self._core.strategy.mm_token_expansion_params
        # No padded_input_ids: the scheduler pads with the final pad values.
        return MultimodalProcessorOutput(
            input_ids=input_ids_list,
            mm_items=mm_items,
            has_causal_image_positions=self._serving_spec.supports_causal_image_positions,
            causal_media_prefix=(
                bool(offsets)
                and offsets.keys() <= self._serving_spec.causal_media_prefix_modalities
                and output.get("mrope_positions") is not None
            ),
            **{
                field: params.get(param)
                for field, param in _OUTPUT_TOKEN_ID_PARAMS.items()
            },
            **{field: output[field] for field in _OUTPUT_FIELDS if field in output},
        )

    def _bind_cache_namespaces(self, mm_items: list[MultimodalDataItem]) -> bool:
        if self._processor_fingerprint is None:
            self._processor_fingerprint = build_processor_fingerprint(
                self, self._core.hf_config
            )
        changed = False
        for item in mm_items:
            changed |= item.bind_processor_fingerprint(self._processor_fingerprint)
        return changed

    def finalize_cache_identities(self, output: MultimodalProcessorOutput) -> None:
        if (
            self._bind_cache_namespaces(output.mm_items)
            and output.padded_input_ids is not None
        ):
            output.padded_input_ids = output.build_padded_input_ids(
                output.input_ids, output.mm_items
            )

    # Adapted from sglang.srt.multimodal.processors.base_processor.BaseMultimodalProcessor.collect_mm_items_from_processor_output.
    def _collect_mm_items(self, output: BatchFeature) -> list[MultimodalDataItem]:
        # One item per modality, from the fields the strategy declares.
        items: dict[Modality, MultimodalDataItem] = {}
        for name, value in output.items():
            modality = self._core.strategy.mm_item_fields.get(name)
            if modality is None:
                continue
            if modality not in items:
                items[modality] = MultimodalDataItem(modality=modality)
            field = "feature" if name in self._core.strategy.mm_feature_fields else name
            items[modality].set(field, value)
        return list(items.values())

    def compute_mrope_positions(self, input_ids, mm_items):
        """M-RoPE from bound items, for requests that arrive already processed.

        Only the scheduler's fallback calls this. It rebuilds the processor output's
        media fields from each item's strategy fields.
        """
        # TODO(rockdu): Corner case: requests that arrive without M-RoPE positions.
        # Check whether every frontend can send positions, so this fallback can be removed.
        strategy = self._core.strategy
        timing_fields = ("second_per_grid_ts", "video_second_per_grid")
        item_fields = {
            name: modality
            for name, modality in strategy.mm_item_fields.items()
            if name not in strategy.mm_feature_fields
        }
        media_items = [(item.modality,) for item in mm_items]
        item_features = [
            {
                name: torch.as_tensor(value)
                for name, value in item.model_specific_data.items()
                if item_fields.get(name) == item.modality and name not in timing_fields
            }
            for item in mm_items
        ]
        params = strategy.mm_token_expansion_params
        output = dict(strategy.merge_media(media_items, item_features))
        if any(name in item_fields for name in timing_fields) and getattr(
            strategy, "uses_second_per_grid_ts", True
        ):
            second_per_grid_ts = concat_mm_item_second_per_grid(mm_items)
            if second_per_grid_ts is not None:
                output["second_per_grid_ts"] = second_per_grid_ts
        output["input_ids"] = unpad_mm_input_ids(
            input_ids,
            mm_items,
            image_token_id=params.get("image_token_id"),
            video_token_id=params.get("video_token_id"),
            audio_token_id=params.get("audio_token_id"),
        )
        return strategy.compute_mrope_positions(output)

    def resolve_image_token_counts(self, images: list) -> list[int]:
        """Per-image expanded token counts, from the HF processor's own helper."""
        image_config = (self._core.mm_process_config or {}).get("image")
        return resolve_hf_image_token_counts(
            self._core._processor, images, image_config
        )

    def clear_preprocess_cache(self) -> None:
        if self.mm_preprocess_cache is not None:
            self._core._item_feature_cache.clear_serving_cache(self.mm_preprocess_cache)

    def _get_gpu_mm_request_gate(self) -> Optional[_TokenizerGpuRequestGate]:
        if "_gpu_mm_request_gate" in self.__dict__:
            return self.__dict__["_gpu_mm_request_gate"]
        if (
            not is_cuda_alike()
            or "_core" not in self.__dict__
            or "_feature_transport" not in self.__dict__
        ):
            self.__dict__["_gpu_mm_request_gate"] = None
            return None
        base_gpu_id = getattr(self._server_args, "base_gpu_id", 0) or 0
        worker_num = int(getattr(self._core, "mm_processor_worker_num", 1))
        gate = build_gpu_mm_request_gate(
            keep_mm_features_on_device=self._feature_transport.keep_mm_features_on_device,
            worker_num=worker_num,
            device_id=base_gpu_id,
        )
        self.__dict__["_gpu_mm_request_gate"] = gate
        return gate

    @asynccontextmanager
    async def gpu_mm_request_slot(
        self, *, enable_idle_trim: bool = True
    ) -> AsyncIterator[None]:
        gate = self._get_gpu_mm_request_gate()
        if gate is None:
            yield
            return
        async with gate.slot(enable_idle_trim=enable_idle_trim):
            yield

    def shutdown(self) -> None:
        gate = self.__dict__.get("_gpu_mm_request_gate")
        if gate is not None:
            gate.shutdown()
        self.hash_executor.shutdown()
        self._core.shutdown()
        self.clear_preprocess_cache()
