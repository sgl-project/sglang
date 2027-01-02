import concurrent
import concurrent.futures
import concurrent.futures.process
import dataclasses
import multiprocessing as mp
import os
import re
import threading
from abc import ABC, abstractmethod
from collections.abc import Callable, Mapping, Sequence
from contextlib import asynccontextmanager, nullcontext
from typing import (
    Any,
    AsyncIterator,
    Dict,
    Iterator,
    List,
    Optional,
    Tuple,
    Union,
)

import numpy as np
import torch
from PIL import Image
from transformers import BaseImageProcessor, PreTrainedTokenizerBase, ProcessorMixin

from sglang.srt.managers.req_types import MultimodalDataItem, MultimodalProcessorOutput
from sglang.srt.multimodal.cache import (
    MultimodalPreprocessCache,
    PreprocessFingerprintProvider,
    build_processor_fingerprint,
)
from sglang.srt.multimodal.cache.identity import (
    next_uncached_identity,
    should_skip_mm_content_hash,
)
from sglang.srt.multimodal.cache.prefix_identity import (
    supports_causal_media_architectures,
)
from sglang.srt.multimodal.media_artifacts.base import (
    ImagePreprocessArtifact,
    MediaArtifactInput,
    _copy_metadata_containers,
    _MediaArtifactCacheCore,
    active_mm_content_hashes,
    build_image_artifact,
    build_image_mm_items,
    using_mm_content_hashes,
)
from sglang.srt.multimodal.media_budget import (
    clear_inherited_media_budget,
    cpu_only_media_tasks,
    wait_for_all,
    worker_result,
)
from sglang.srt.multimodal.media_io import (
    GPUImageDecodeMode,
    ImageData,
    configure_media_url_security,
    media_url_security_config,
)
from sglang.srt.multimodal.modality import Modality, MultimodalInputFormat
from sglang.srt.multimodal.multimodal_processor_mixin import (
    MultimodalProcessorMixin,
    _tokenizer_of,
    _TokenizerGpuRequestGate,
    build_gpu_mm_request_gate,
)
from sglang.srt.multimodal.processors.hash_executor import MultimodalHashExecutor
from sglang.srt.multimodal.processors.processor_config import MultimodalProcessorConfig
from sglang.srt.multimodal.serving_preprocessing import (
    apply_npu_image_preprocess_patches,
    fast_image_processor_device,
    preprocessing_competes_with_the_scheduler,
    resolve_auto_mm_processor_worker_num,
    resolve_hf_image_token_counts,
    retry_on_cpu_after_gpu_oom,
)
from sglang.srt.multimodal.transport.feature_transport import (
    MultimodalFeatureTransport,
)
from sglang.srt.multimodal.transport.host_copy import move_feature_to_cpu
from sglang.srt.runtime_context import (
    get_exec,
    get_mm,
    get_serving,
)
from sglang.srt.utils import envs, is_cuda_alike, logger, video_decoder
from sglang.srt.utils.device import get_device_sm, is_cuda
from sglang.srt.utils.process import kill_itself_when_parent_died


@dataclasses.dataclass
class BaseMultiModalProcessorOutput:
    # input_text with all multimodality placeholder token expanded
    input_text: str

    # original pre-tokenized ids, useful for processor_output/precomputed inputs,
    # when they already carry the input ids
    input_ids: Optional[Union[List[int], torch.Tensor]] = None

    # frames loaded from image, in given order
    images: Optional[list[Union[Image.Image, dict]]] = dataclasses.field(
        default_factory=list
    )

    # videos
    videos: Optional[list[Union[torch.Tensor, dict]]] = dataclasses.field(
        default_factory=list
    )

    # audios
    audios: Optional[list[Union[np.ndarray, dict]]] = dataclasses.field(
        default_factory=list
    )

    def organize_results(self) -> List[Tuple[Modality, Any]]:
        """

        :return: a list of results, with their corresponding modalities
        """
        return (
            [(Modality.IMAGE, data) for data in self.images]
            + [(Modality.VIDEO, data) for data in self.videos]
            + [(Modality.AUDIO, data) for data in self.audios]
        )


@dataclasses.dataclass
class MultimodalSpecialTokens:
    image_token: Optional[Union[str, List[str]]] = None
    video_token: Optional[Union[str, List[str]]] = None
    audio_token: Optional[Union[str, List[str]]] = None

    image_token_id: Optional[int] = None
    video_token_id: Optional[int] = None
    audio_token_id: Optional[int] = None

    image_token_regex: Optional[re.Pattern] = None
    video_token_regex: Optional[re.Pattern] = None
    audio_token_regex: Optional[re.Pattern] = None

    combined_regex: Optional[re.Pattern] = None

    def build(self, processor):
        self.convert_to_strs(processor)
        self.parse_regex()
        self.get_combined_regex()
        return self

    def convert_to_str(self, token: Union[str, int], processor) -> str:
        if token is None:
            return token
        if isinstance(token, str):
            return token
        return processor.tokenizer.convert_ids_to_tokens([token])[0]

    def convert_to_strs(self, processor):
        if not self.image_token:
            self.image_token = self.convert_to_str(self.image_token_id, processor)
        if not self.video_token:
            self.video_token = self.convert_to_str(self.video_token_id, processor)
        if not self.audio_token:
            self.audio_token = self.convert_to_str(self.audio_token_id, processor)

    def get_modality_of_token(self, token: str) -> Optional[Modality]:
        """
        :return: the modality associated with the given token, if the token is a special_token or matches with the multimodal token regex
        """
        modality = {
            self.image_token: Modality.IMAGE,
            self.video_token: Modality.VIDEO,
            self.audio_token: Modality.AUDIO,
        }.get(token)
        if modality:
            return modality

        for regex, modality in [
            (self.image_token_regex, Modality.IMAGE),
            (self.video_token_regex, Modality.VIDEO),
            (self.audio_token_regex, Modality.AUDIO),
        ]:
            if regex and regex.match(token):
                return modality

        return None

    def get_token_id_by_modality(self, modality: Modality) -> Optional[int]:
        return {
            Modality.IMAGE: self.image_token_id,
            Modality.VIDEO: self.video_token_id,
            Modality.AUDIO: self.audio_token_id,
        }.get(modality)

    def parse_regex(self):
        if self.image_token_regex is None and self.image_token is not None:
            self.image_token_regex = re.compile(re.escape(self.image_token))
        if self.video_token_regex is None and self.video_token is not None:
            self.video_token_regex = re.compile(re.escape(self.video_token))
        if self.audio_token_regex is None and self.audio_token is not None:
            self.audio_token_regex = re.compile(re.escape(self.audio_token))

    def get_combined_regex(self) -> re.Pattern:
        """
        Builds and returns a regex, used to split input str into tokens (with mm special tokens)
        """
        if self.combined_regex:
            return self.combined_regex
        tokens = [
            self.image_token_regex,
            self.video_token_regex,
            self.audio_token_regex,
        ]
        patterns = []
        flags = 0
        for t in tokens:
            if t is not None:
                patterns.append(t.pattern)
                flags |= t.flags
        combined = "(" + "|".join(f"(?:{p})" for p in patterns) + ")"
        self.combined_regex = re.compile(combined, flags)
        return self.combined_regex


def _placeholder_mismatch_error(
    *,
    multimodal_tokens: MultimodalSpecialTokens,
    text_parts: List[str],
    modality: Modality,
    data_by_modality: dict[Modality, Optional[list]],
) -> ValueError:
    num_placeholders = sum(
        multimodal_tokens.get_modality_of_token(part) == modality for part in text_parts
    )
    num_items = len(data_by_modality[modality] or [])
    name = modality.name.lower()
    return ValueError(
        f"Prompt has {num_placeholders} {name} placeholders "
        f"but {num_items} {name} inputs were provided"
    )


def _forget_parent_executor_wakeups():
    # A forked worker inherits the parent's executor wakeups, whose locks a parent
    # thread may hold at fork time; since Python 3.12.8 / 3.13.1 the worker's exit
    # hook takes those locks, so the worker would never exit.
    concurrent.futures.process._threads_wakeups.clear()


def _init_cpu_worker(media_url_policy: tuple) -> None:
    kill_itself_when_parent_died()
    _forget_parent_executor_wakeups()
    clear_inherited_media_budget()
    # A spawned worker starts from the default media policy, not the server's.
    configure_media_url_security(*media_url_policy)


def _pixel_values_transport_dtype(model_dtype: Optional[torch.dtype]):
    # Every served vision tower casts pixel values to its patch-embed dtype,
    # the model dtype, before any arithmetic, so casting earlier is bit-identical.
    if model_dtype == torch.float16:
        return model_dtype
    if model_dtype != torch.bfloat16:
        return None
    # Below sm80 the runner builds the model in fp16 whatever the config says
    # (legacy_gpu_dtype). Which visible GPUs run the tower depends on the
    # deployment (DP replicas, PP stages, Ray, elastic EP), so any pre-sm80 GPU
    # keeps fp32, the transport dtype before this cast existed.
    if is_cuda():
        legacy = [i for i in range(torch.cuda.device_count()) if get_device_sm(i) < 80]
        if legacy:
            logger.info(
                "Sending fp32 pixel values: visible GPU %s is below sm80.", legacy
            )
            return None
    return model_dtype


class _PoolThreadState(threading.local):
    gpu_selected = False


# scalar HF ProcessorMixin attributes that affect image tokenization or patch geometry
_PROCESSOR_FINGERPRINT_ATTRS = (
    "patch_size",
    "spatial_merge_size",
    "image_seq_length",
    "downsample_ratio",
    "pixel_shuffle_ratio",
    "use_image_special_tokens",
    "vision_feature_select_strategy",
    "num_additional_image_tokens",
)


def _hf_processor_image_token(processor: ProcessorMixin) -> Optional[str]:
    if "image_token" in processor.__dict__:
        token = processor.__dict__["image_token"]
        return token if isinstance(token, str) else None
    for cls in type(processor).__mro__:
        if "image_token" in cls.__dict__:
            descriptor = cls.__dict__["image_token"]
            token = (
                descriptor.__get__(processor, type(processor))
                if isinstance(descriptor, property)
                else descriptor
            )
            return token if isinstance(token, str) else None
    return None


def _image_processor_fingerprint(processor: Any) -> Optional[dict[str, Any]]:
    if not isinstance(processor, ProcessorMixin):
        return None
    image_processor = processor.__dict__.get("image_processor")
    if not isinstance(image_processor, BaseImageProcessor):
        return None
    processor_attrs = {
        key: processor.__dict__[key]
        for key in _PROCESSOR_FINGERPRINT_ATTRS
        if key in processor.__dict__
    }
    return {
        "class": (
            f"{type(image_processor).__module__}.{type(image_processor).__qualname__}"
        ),
        "config": image_processor.to_dict(),
        "processor_attrs": processor_attrs,
    }


class BaseMultimodalProcessor(_MediaArtifactCacheCore, MultimodalProcessorMixin, ABC):
    causal_media_prefix_models = ()
    causal_media_prefix_modalities = (Modality.IMAGE,)
    models = []
    # Redo preprocessing on CPU when the GPU runs out of memory (the tokenizer
    # process shares its GPU with the scheduler); the other outcome is a 500.
    retry_on_cpu_after_gpu_oom = True
    prefer_tokenized_input = False
    generates_input_ids_from_raw_prompt = False
    # Set by processors that already build input_ids from the request's own
    # tokens, so the retokenize-avoidance rebuild below has nothing to add.
    preserve_processor_input_ids = False
    # None lets the worker count follow where preprocessing actually runs; a
    # model that measured its own optimum assigns a number instead. See
    # `_resolve_auto_mm_processor_worker_num`.
    auto_mm_processor_worker_num = None
    # Models opt in by assigning a non-zero default. A user-provided server
    # argument overrides this value; zero disables storage and cache-key work.
    auto_mm_preprocess_cache_size_mb = 0
    # Set by processors whose requests go through the preprocess cache; others
    # get no cache, whatever its size argument says.
    uses_preprocess_cache = False
    # opt-in flag for standard HF ProcessorMixin subclasses whose image-only
    # requests go through load_mm_data + process_and_combine_mm_data_async
    generic_image_preprocess_cache = False
    artifact_modality = Modality.IMAGE
    support_dynamic_frame_expansion = False
    mm_preprocess_cache: Optional[MultimodalPreprocessCache] = None
    processor_fingerprint: Optional[str] = None
    # Artifact-based processors may keep their prompt/M-RoPE fast path even
    # when artifact retention is disabled.
    uses_media_artifacts_without_cache = False
    # Modality -> placeholder text inserted where a 'string'-format chat template
    # would drop media parts; None keeps the text-only flattening.
    string_content_media_placeholders: Optional[Dict[str, str]] = None
    # Placeholder tokens that the loader matches per modality; a processor without
    # them reads media its own way, so callers cannot tell which media it reads.
    mm_tokens: Optional[MultimodalSpecialTokens] = None
    # `has_video_understanding` on /model_info. None derives the answer in
    # `supports_video_input`; a processor that reads or rejects video its own
    # way, invisibly to that derivation, declares the answer here.
    video_input_support: Optional[bool] = None
    # Video decode device for the loaders; None keeps the class's video placement.
    _video_decode_device: Optional[str] = None
    # Image decode mode for the loaders; None keeps the class's decode mode.
    _gpu_image_decode_override: Optional[GPUImageDecodeMode] = None
    # Set only where the vision tower casts pixel values to the model dtype
    # before any arithmetic; the processor then sends them in that dtype.
    pixel_values_in_model_dtype = False
    tokenizer_padding = True
    disable_fast_image_processor = False
    _pixel_values_dtype: Optional[torch.dtype] = None

    def __init__(
        self, hf_config, server_args, _processor, transport_mode, *args, **kwargs
    ):
        self.server_args = server_args
        self.transport_mode = transport_mode
        self._feature_transport = MultimodalFeatureTransport(
            get_mm().mm_feature_transport,
            base_gpu_id=server_args.base_gpu_id,
            skip_mm_pool=kwargs.get("skip_mm_pool", False),
        )
        self.skip_tokenizer_init = get_serving().skip_tokenizer_init

        processor_config = MultimodalProcessorConfig(
            image_processor_backend=get_mm().image_processor_backend,
            mm_process_config=get_mm().mm_process_config,
            # A processor built without the feature pool runs its calls synchronously.
            mm_processor_worker_num=(
                1
                if kwargs.get("skip_mm_pool", False)
                else get_mm().mm_processor_worker_num
            ),
            mm_io_worker_num=get_mm().mm_io_worker_num
            or int(os.environ.get("SGLANG_IO_WORKERS", 0)),
            mm_decode_slots=get_mm().mm_decode_slots,
            allowed_media_domains=get_mm().allowed_media_domains,
            media_url_max_file_size_mb=get_mm().media_url_max_file_size_mb,
            media_url_timeout=get_mm().media_url_timeout,
            allow_local_media_files=get_mm().allow_local_media_files,
            allow_private_media_hosts=get_mm().allow_private_media_hosts,
            allowed_local_media_paths=get_mm().allowed_local_media_paths,
        )
        MultimodalProcessorMixin._initialize_processor(
            self, hf_config, _processor, processor_config=processor_config
        )
        # nvJPEG and GPU video decode would allocate on the GPU that CPU
        # preprocessing keeps free.
        if get_mm().mm_preprocessing_device == "cpu":
            self.gpu_image_decode = False
            self._gpu_image_decode_override = False
            self._video_decode_device = "cpu"
        self._cpu_executor_lock = threading.Lock()
        self.cpu_executor = self._create_cpu_executor()

        # Each tokenizer worker is a separate process with its own CPU cache.
        # Split the requested service-wide budget so increasing worker count
        # does not silently multiply host-memory usage.
        requested_cache_mb = get_mm().mm_preprocess_cache_size_mb
        total_cache_mb = (
            self.auto_mm_preprocess_cache_size_mb
            if requested_cache_mb is None
            else requested_cache_mb
        )
        if not (self.uses_preprocess_cache or self.generic_image_preprocess_cache):
            if requested_cache_mb:
                logger.warning(
                    "%s does not use the multimodal preprocess cache; "
                    "--mm-preprocess-cache-size-mb=%d is ignored.",
                    type(self).__name__,
                    requested_cache_mb,
                )
            total_cache_mb = 0
        tokenizer_worker_num = max(int(get_serving().tokenizer_worker_num), 1)
        worker_cache_bytes = total_cache_mb * 1024 * 1024 // tokenizer_worker_num
        self.mm_preprocess_cache = MultimodalPreprocessCache(
            max_size_bytes=worker_cache_bytes,
            max_entries=8192,
            admission=get_mm().mm_preprocess_cache_admission,
        )
        self.trust_mm_content_hashes = bool(get_mm().trust_mm_content_hashes)
        # Compute lazily once for both preprocess and encoder-cache identities.
        self.processor_fingerprint = (
            build_processor_fingerprint(self, hf_config)
            if self.mm_preprocess_cache.enabled
            or self.uses_media_artifacts_without_cache
            else None
        )
        if self.mm_preprocess_cache.enabled:
            logger.info(
                "Multimodal preprocess cache enabled for %s: %d MiB total "
                "(%d MiB per tokenizer worker), at most 8192 entries, "
                "admission %r; caller content hashes are %s.",
                type(self).__name__,
                total_cache_mb,
                worker_cache_bytes // (1024 * 1024),
                self.mm_preprocess_cache.admission,
                "trusted" if self.trust_mm_content_hashes else "verified",
            )
        self.hash_executor = MultimodalHashExecutor()

        # FIXME: not accurate, model and image specific
        self.NUM_TOKEN_PER_FRAME = 330

        # Mapping from attribute names to modality types
        self.ATTR_NAME_TO_MODALITY = {
            # Image-related attributes
            "pixel_values": Modality.IMAGE,
            "image_sizes": Modality.IMAGE,
            "image_grid_thw": Modality.IMAGE,
            "image_attention_mask": Modality.IMAGE,
            "image_emb_mask": Modality.IMAGE,
            "images_spatial_crop": Modality.IMAGE,
            "images_crop": Modality.IMAGE,
            "has_local_crops": Modality.IMAGE,
            "spatial_crop_shapes": Modality.IMAGE,
            "has_images": Modality.IMAGE,
            "tgt_size": Modality.IMAGE,
            "image_grid_hws": Modality.IMAGE,
            "aspect_ratio_ids": Modality.IMAGE,
            "aspect_ratio_mask": Modality.IMAGE,
            "num_patches": Modality.IMAGE,
            "patch_pixel_values": Modality.IMAGE,
            "block_sizes": Modality.IMAGE,
            "grid_thws": Modality.IMAGE,  # for kimi k2.5
            # Audio-related attributes
            "audio_features": Modality.AUDIO,
            "audio_feature_lens": Modality.AUDIO,
            "input_features": Modality.AUDIO,
            "input_features_mask": Modality.AUDIO,
            "audio_attention_mask": Modality.AUDIO,
            "feature_attention_mask": Modality.AUDIO,
            # Video-related attributes
            "pixel_values_videos": Modality.VIDEO,
            "second_per_grid_ts": Modality.VIDEO,
            "video_grid_thw": Modality.VIDEO,
            # Generic attributes that could apply to multiple modalities
            # "precomputed_embeddings" - handled specially as it can be any modality
        }

    def normalize_chat_messages(
        self, messages: list[dict[str, Any]], template_kwargs: dict[str, Any]
    ) -> Optional[list[dict[str, Any]]]:
        """Return messages in native prompt order, or None to defer to the template."""
        return None

    def bind_model_dtype(self, model_dtype: Optional[torch.dtype]) -> None:
        """Send pixel values in the model dtype where this processor opts in."""
        if self.pixel_values_in_model_dtype:
            new_dtype = _pixel_values_transport_dtype(model_dtype)
            if new_dtype != self._pixel_values_dtype:
                self._pixel_values_dtype = new_dtype
                self._refresh_processor_fingerprint()

    def _refresh_processor_fingerprint(self) -> None:
        """Recompute the processor fingerprint after post-init config or dtype changes."""
        if self.mm_preprocess_cache is not None and self.mm_preprocess_cache.enabled:
            self.mm_preprocess_cache.clear()
        if self.processor_fingerprint is not None:
            self.processor_fingerprint = build_processor_fingerprint(
                self, self.hf_config
            )

    using_mm_content_hashes = staticmethod(using_mm_content_hashes)

    @staticmethod
    def _resolve_request_content_hashes(
        image_data: Sequence[Any],
        content_hashes: Optional[Sequence[Optional[str]]] = None,
    ) -> Optional[list[Optional[str]]]:
        if content_hashes is not None:
            return list(content_hashes)
        active = active_mm_content_hashes()
        if active is not None:
            return list(active)
        inline = [
            item.content_hash
            if isinstance(item, ImageData)
            else (item.get("content_hash") if isinstance(item, Mapping) else None)
            for item in image_data
        ]
        return inline if any(h is not None for h in inline) else None

    @property
    def keep_mm_features_on_device(self) -> bool:
        """Whether feature transport expects processor outputs to stay on GPU."""
        return self._feature_transport.keep_mm_features_on_device

    @property
    def cudaipc_mmfeature_pool(self):
        # None until a feature or an embedding override has allocated the pool.
        return self._feature_transport.cudaipc_mmfeature_pool

    def get_cuda_ipc_pool(self):
        # Shared with PositionalEmbedsTransport; the first call allocates the pool.
        return self._feature_transport.get_cuda_ipc_pool()

    def preprocess_fingerprint_payload(self) -> dict[str, Any]:
        """Return every stable setting that can change a media artifact.

        The payload is hashed once at startup and becomes part of every
        artifact key. Model processors must extend this method when they add an
        output-affecting option. The wrapped HF processor can expose its own
        typed payload through ``PreprocessFingerprintProvider``.
        """
        wrapped_processor = (
            self._processor.preprocess_fingerprint_payload()
            if isinstance(self._processor, PreprocessFingerprintProvider)
            else None
        )
        return {
            "wrapper_class": (
                f"{type(self._processor).__module__}."
                f"{type(self._processor).__qualname__}"
            ),
            "image_processor": _image_processor_fingerprint(self._processor),
            "gpu_image_decode": self.gpu_image_decode,
            "gpu_video_decode": self.gpu_video_decode,
            "video_decode_device": (
                self._video_decode_device
                if self._video_decode_device is not None
                else self.video_preprocessing_device
            ),
            "video_decoder_backend": video_decoder._BACKEND,
            "apply_exif_orientation": self.apply_exif_orientation,
            "smart_rgb_conversion": self.smart_rgb_conversion,
            "artifact_discard_alpha_channel": self.artifact_discard_alpha_channel,
            "image_processor_backend": self.image_processor_backend,
            "disable_fast_image_processor": self.disable_fast_image_processor,
            "pixel_values_dtype": self._pixel_values_dtype,
            "mm_preprocessing_device": get_mm().mm_preprocessing_device,
            "feature_transport": self._feature_transport.mm_feature_transport,
            "image_config": self.image_config,
            "video_config": self.video_config,
            "audio_config": self.audio_config,
            "wrapped_processor": wrapped_processor,
        }

    def clear_preprocess_cache(self) -> None:
        """Drop artifacts and reject cache writes from pre-flush work.

        Active requests continue and still receive their preprocessing result;
        they simply cannot repopulate the freshly cleared cache.
        """
        self.mm_preprocess_cache.clear()

    def shutdown(self) -> None:
        """Drop cached artifacts and stop every processor-side executor."""
        gate = self.__dict__.get("_gpu_mm_request_gate")
        if gate is not None:
            gate.shutdown()
        self.clear_preprocess_cache()
        self.hash_executor.shutdown()
        self.cpu_executor.shutdown(wait=False, cancel_futures=True)
        super().shutdown()

    def _get_gpu_mm_request_gate(self) -> Optional[_TokenizerGpuRequestGate]:
        if "_gpu_mm_request_gate" in self.__dict__:
            return self.__dict__["_gpu_mm_request_gate"]
        if (
            not is_cuda_alike()
            or "_processor" not in self.__dict__
            or "_feature_transport" not in self.__dict__
        ):
            self.__dict__["_gpu_mm_request_gate"] = None
            return None
        server_args = getattr(self, "server_args", None)
        base_gpu_id = getattr(server_args, "base_gpu_id", 0) or 0
        gate = build_gpu_mm_request_gate(
            keep_mm_features_on_device=self.keep_mm_features_on_device,
            worker_num=int(getattr(self, "mm_processor_worker_num", 1)),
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

    def _worker_task_setup(self):
        if not is_cuda_alike():
            return None
        thread = _PoolThreadState()

        def select_base_gpu_once():
            # Pool tasks restore any device they enter, so a thread keeps its first selection.
            if not thread.gpu_selected:
                self._select_base_gpu()
                thread.gpu_selected = True

        return select_base_gpu_once

    def _select_base_gpu(self):
        # nvJPEG, GPU video decode and preprocessing use bare "cuda", cuda:0 on a
        # pool thread. set_device opens a CUDA context, so tasks submitted CPU-only
        # and processors that decode nothing on the GPU skip it.
        if self._decodes_media_on_gpu():
            torch.cuda.set_device(self.server_args.base_gpu_id)

    def _decodes_media_on_gpu(self) -> bool:
        # A custom processor (MiMo-V2) may have no HF image or video processor
        # but still declare its media tokens.
        processor, tokens = self._processor, self.mm_tokens
        takes_images = hasattr(processor, "image_processor") or (
            tokens is not None and tokens.image_token is not None
        )
        takes_video = hasattr(processor, "video_processor") or (
            tokens is not None and tokens.video_token is not None
        )
        return (takes_images and bool(self.gpu_image_decode)) or (
            takes_video
            and self.gpu_video_decode
            and self.video_preprocessing_device != "cpu"
        )

    def supports_video_input(self) -> bool:
        if self.video_input_support is not None:
            return self.video_input_support
        # On the generic `load_mm_data` path, no declared video token means
        # video items are never collected, so `mm_tokens` is the capability.
        tokens = self.mm_tokens
        if tokens is not None and (
            tokens.video_token is not None
            or tokens.video_token_id is not None
            or tokens.video_token_regex is not None
        ):
            return True
        # A checkpoint without video can carry `video_processor` as None.
        processor = self._processor
        return (
            hasattr(processor, "video_processor")
            and processor.video_processor is not None
        )

    def _on_base_gpu(self):
        """Run media work on the GPU this processor's worker threads use."""
        if not is_cuda_alike() or not self._decodes_media_on_gpu():
            return nullcontext()
        return torch.cuda.device(self.server_args.base_gpu_id)

    def _create_cpu_executor(self) -> concurrent.futures.ProcessPoolExecutor:
        start_method = (
            "spawn"
            if self._feature_transport.mm_feature_transport == "cuda_vmm"
            else "fork"
        )
        return concurrent.futures.ProcessPoolExecutor(
            mp_context=mp.get_context(start_method),
            max_workers=int(os.environ.get("SGLANG_CPU_WORKERS", os.cpu_count())),
            initializer=_init_cpu_worker,
            initargs=(media_url_security_config(),),
        )

    def _replace_broken_cpu_executor(
        self, failed_executor: concurrent.futures.ProcessPoolExecutor
    ) -> None:
        """Replace a failed preprocess pool once across concurrent requests."""
        with self._cpu_executor_lock:
            if self.cpu_executor is not failed_executor:
                return
            self.cpu_executor = self._create_cpu_executor()
        logger.warning("Replaced a broken multimodal CPU preprocess pool")
        threading.Thread(
            target=self._shutdown_broken_cpu_executor,
            args=(failed_executor,),
            name="sglang-mm-cpu-pool-cleanup",
            daemon=True,
        ).start()

    @staticmethod
    def _shutdown_broken_cpu_executor(
        failed_executor: concurrent.futures.ProcessPoolExecutor,
    ) -> None:
        try:
            failed_executor.shutdown(wait=False, cancel_futures=True)
        except Exception:
            logger.warning(
                "Failed to shut down a broken multimodal CPU preprocess pool",
                exc_info=True,
            )

    def compute_mrope_positions(self, input_ids, mm_items):
        """Compute M-RoPE positions from expanded input_ids and multimodal items.

        Returns (mrope_positions, mrope_position_delta) or (None, None) if the
        model does not use M-RoPE.
        """
        return None, None

    @property
    def spatial_merge_size(self):
        return self.hf_config.vision_config.spatial_merge_size

    def build_input_ids(
        self, prompt, img_grid_thw=None, video_grid_thw=None, audio_seq_lens=None
    ):
        """
        Use prompt, img_grid_thw, video_grid_thw, and audio_seq_lens to build input_ids.
        Supports image, video, and audio tokens.
        """
        if not isinstance(prompt, list):
            prompt = self._tokenizer.encode(prompt)

        img_token_id = getattr(self, "IM_TOKEN_ID", None)
        video_token_id = getattr(self, "VIDEO_TOKEN_ID", None)
        audio_token_id = getattr(self, "audio_token_id", None)
        spatial_merge_size = getattr(self, "spatial_merge_size", 1)

        input_ids = []
        offsets = []

        cur_idx = 0

        # Use img_token_id instead of im_start_id, because a dummy im_start_id
        # may be generated by the tokenizer.
        vision_start_indices = []
        for i in range(len(prompt) - 1):
            if img_token_id is not None and prompt[i + 1] == img_token_id:
                vision_start_indices.append((i, Modality.IMAGE))
            elif video_token_id is not None and prompt[i + 1] == video_token_id:
                vision_start_indices.append((i, Modality.VIDEO))
            elif audio_token_id is not None and prompt[i + 1] == audio_token_id:
                vision_start_indices.append((i, Modality.AUDIO))
        # get modality list with order preserved
        modality_list = [modality for _, modality in vision_start_indices]

        img_idx = 0
        video_idx = 0
        audio_idx = 0
        for mm_start_idx, modality in vision_start_indices:
            if modality == Modality.IMAGE:
                mm_token_num = img_grid_thw[img_idx].prod() // (spatial_merge_size**2)
                mm_token_id = img_token_id
                img_idx += 1
            elif modality == Modality.VIDEO:
                mm_token_num = video_grid_thw[video_idx].prod() // (
                    spatial_merge_size**2
                )
                mm_token_id = video_token_id
                video_idx += 1
            elif modality == Modality.AUDIO:
                mm_token_num = int(audio_seq_lens[audio_idx].item())
                mm_token_id = audio_token_id
                audio_idx += 1
            else:
                raise ValueError(f"Invalid modality: {modality}")
            assert cur_idx <= mm_start_idx

            input_ids.extend(prompt[cur_idx : mm_start_idx + 1])
            mm_offset_start = len(input_ids)
            input_ids.extend([mm_token_id] * mm_token_num)
            cur_idx = (
                mm_start_idx + 2
            )  # jump to img_end_id, video_end_id, or audio_end_id
            offsets.append((mm_offset_start, len(input_ids) - 1))
        else:
            input_ids.extend(prompt[cur_idx:])

        return input_ids, offsets, modality_list

    def get_mm_data(self, prompt, embeddings, **kwargs):
        img_grid_thw = kwargs.get("img_grid_thw", None)
        video_grid_thw = kwargs.get("video_grid_thw", None)
        audio_feature_lens = kwargs.get("audio_feature_lens", None)

        input_ids, offsets, modality_list = self.build_input_ids(
            prompt,
            img_grid_thw=img_grid_thw,
            video_grid_thw=video_grid_thw,
            audio_seq_lens=audio_feature_lens,
        )
        assert all(isinstance(modality, Modality) for modality in modality_list)

        mm_items = []
        consumed_per_modality = {}

        for modality, offset in zip(modality_list, offsets):
            num_tokens = offset[1] - offset[0] + 1
            embedding_start = consumed_per_modality.get(modality, 0)
            embedding_slice = embeddings[modality][
                embedding_start : embedding_start + num_tokens
            ]
            consumed_per_modality[modality] = embedding_start + num_tokens
            mm_items.append(
                MultimodalDataItem(
                    modality=modality,
                    offsets=[offset],
                    precomputed_embeddings=embedding_slice,
                )
            )

        return MultimodalProcessorOutput(
            input_ids=input_ids,
            mm_items=mm_items,
            im_start_id=self.IM_START_TOKEN_ID,
            im_end_id=self.IM_END_TOKEN_ID,
            im_token_id=self.IM_TOKEN_ID,
            video_token_id=getattr(self, "VIDEO_TOKEN_ID", None),
        )

    def get_validated_mm_data(
        self,
        prompt,
        embeddings: Dict[Modality, torch.Tensor],
        **kwargs,
    ) -> MultimodalProcessorOutput:
        """Build EPD multimodal inputs and validate the embedding layout.

        Model processors may override ``get_mm_data`` to rebuild their prompt
        layout. This shared wrapper ensures every override consumes exactly the
        encoder rows it received before the result reaches the scheduler.
        """
        output = self.get_mm_data(prompt, embeddings, **kwargs)
        self._validate_precomputed_embedding_layout(output, embeddings)
        return output

    @staticmethod
    def _validate_precomputed_embedding_layout(
        output: MultimodalProcessorOutput,
        embeddings: Dict[Modality, torch.Tensor],
    ) -> None:
        consumed_per_modality = {modality: 0 for modality in embeddings}

        for item in output.mm_items:
            embedding = item.precomputed_embeddings
            if not isinstance(embedding, torch.Tensor):
                raise RuntimeError(
                    "EPD multimodal items must contain tensor embeddings; "
                    f"got {type(embedding).__name__} for "
                    f"{item.modality.name.lower()}"
                )

            num_rows = embedding.shape[0]
            if item.offsets is not None:
                expected_rows = sum(end - start + 1 for start, end in item.offsets)
                if num_rows != expected_rows:
                    raise RuntimeError(
                        "Precomputed multimodal embedding length mismatch for "
                        f"{item.modality.name.lower()}: expected {expected_rows} "
                        f"rows from prompt offsets, got {num_rows}"
                    )

            if item.modality not in consumed_per_modality:
                raise RuntimeError(
                    "EPD processor returned an unexpected embedding modality: "
                    f"{item.modality.name.lower()}"
                )
            consumed_per_modality[item.modality] += num_rows

        for modality, embedding in embeddings.items():
            if not isinstance(embedding, torch.Tensor):
                raise RuntimeError(
                    "EPD encoder output must contain tensor embeddings; "
                    f"got {type(embedding).__name__} for {modality.name.lower()}"
                )
            consumed_rows = consumed_per_modality[modality]
            if consumed_rows != embedding.shape[0]:
                raise RuntimeError(
                    "Precomputed multimodal embedding consumption mismatch for "
                    f"{modality.name.lower()}: received {embedding.shape[0]} rows, "
                    f"consumed {consumed_rows}"
                )

    def _resolve_processor(self, processor=None):
        if processor is None:
            return self._processor, self._tokenizer
        return processor, _tokenizer_of(processor)

    def _preprocessing_competes_with_the_scheduler(self) -> bool:
        return preprocessing_competes_with_the_scheduler(
            self._processor,
            disable_fast_image_processor=self.disable_fast_image_processor,
            rl_on_policy_target=get_exec().deterministic.rl_on_policy_target,
            mm_preprocessing_device=get_mm().mm_preprocessing_device,
        )

    def _resolve_auto_mm_processor_worker_num(self) -> int:
        return resolve_auto_mm_processor_worker_num(
            competes_with_the_scheduler=self._preprocessing_competes_with_the_scheduler(),
            declared=self.auto_mm_processor_worker_num,
        )

    def _fast_image_processor_device(self, processor) -> Optional[str]:
        # Engines sharing a tokenizer process each carry their own base_gpu_id.
        device = fast_image_processor_device(
            processor,
            base_gpu_id=self.server_args.base_gpu_id,
            rl_on_policy_target=get_exec().deterministic.rl_on_policy_target,
            mm_preprocessing_device=get_mm().mm_preprocessing_device,
        )
        if device == "npu":
            apply_npu_image_preprocess_patches(processor)
        return device

    def _processor_call_device(self, processor, has_videos: bool) -> Optional[str]:
        device = None
        if (
            hasattr(processor, "image_processor")
            and isinstance(processor.image_processor, BaseImageProcessor)
            and not self.disable_fast_image_processor
        ):
            device = self._fast_image_processor_device(processor)
        # Long-video preprocessing stays on CPU to avoid competing with scheduler GPU pools.
        if has_videos and self.video_preprocessing_device is not None:
            device = self.video_preprocessing_device
        return device

    def _video_processor_device(self) -> Optional[str]:
        return self._processor_call_device(self._processor, True)

    def process_mm_data(
        self,
        input_text,
        images=None,
        videos=None,
        audios=None,
        processor=None,
        processor_video_config: Optional[Dict[str, Any]] = None,
        **kwargs,
    ) -> dict:
        """
        process multimodal data with transformers AutoProcessor
        """
        processor, tokenizer = self._resolve_processor(processor)

        if images:
            kwargs["images"] = images
            if self.image_config:
                kwargs.setdefault("images_kwargs", {}).update(self.image_config)
        if videos:
            kwargs["videos"] = videos
            video_config = (
                self.video_config
                if processor_video_config is None
                else processor_video_config
            )
            if video_config:
                kwargs.setdefault("videos_kwargs", {}).update(video_config)
        if audios:
            if processor.__class__.__name__ in {
                "Gemma3nProcessor",
                "Gemma4Processor",
                "Gemma4UnifiedProcessor",
                "GlmAsrProcessor",
                "GraniteSpeechProcessor",
                "Qwen2AudioProcessor",
                "Qwen3ASRProcessor",
                "Qwen3OmniMoeProcessor",
            }:
                # Note(Xinyuan): for gemma3n, ref: https://github.com/huggingface/transformers/blob/ccf2ca162e33f381e454cdb74bf4b41a51ab976d/src/transformers/models/gemma3n/processing_gemma3n.py#L107
                kwargs["audio"] = audios
                kwargs.setdefault("audio_kwargs", {})
                kwargs["audio_kwargs"].setdefault("truncation", False)
            else:
                kwargs["audios"] = audios
            if self.audio_config:
                kwargs.setdefault("audio_kwargs", {}).update(self.audio_config)

        # The CUDA pool follows the device the call runs on.
        processor_device = self._processor_call_device(processor, bool(videos))
        if processor_device is not None:
            kwargs["device"] = processor_device

        if self._prompt_starts_with_added_bos(
            tokenizer=tokenizer, input_text=input_text
        ):
            kwargs.setdefault("add_special_tokens", False)

        return retry_on_cpu_after_gpu_oom(
            lambda: self._call_processor(
                processor, input_text, processor_device, kwargs
            ),
            lambda: self._call_processor(
                processor, input_text, "cpu", {**kwargs, "device": "cpu"}
            ),
            device=kwargs.get("device") if self.retry_on_cpu_after_gpu_oom else None,
            what=f"Multimodal preprocessing of {len(images) if images else 0} image(s)",
        )

    def _prompt_starts_with_added_bos(self, tokenizer, input_text) -> bool:
        # Avoid double BOS when the chat template already wrote one.
        if not (self._tokenizer_auto_adds_specials and isinstance(input_text, str)):
            return False
        bos = getattr(tokenizer, "bos_token", None)
        return bool(bos) and input_text.startswith(bos)

    def _call_processor(self, processor, input_text, processor_device, kwargs) -> dict:
        with self._temporary_fast_processor_cuda_pool(processor_device):
            result = processor.__call__(
                text=[input_text],
                padding=self.tokenizer_padding,
                return_tensors="pt",
                **kwargs,
            )
            self._move_processor_output_to_cpu(result)

        return result

    @abstractmethod
    async def process_mm_data_async(
        self,
        image_data,
        audio_data,
        input_text,
        request_obj,
        **kwargs,
    ) -> Optional[Dict[str, Any]]:
        pass

    @classmethod
    def _all_mm_data_is_preprocessed(cls, *data_lists):
        has_mm_data = False
        for data_list in data_lists:
            if not data_list:
                continue
            if not isinstance(data_list, list):
                data_list = [data_list]
            for item in data_list:
                if item is None:
                    continue
                has_mm_data = True
                if not cls._is_preprocessed_input(item):
                    return False
        return has_mm_data

    def submit_data_loading_tasks(
        self,
        text_parts: List[str],
        multimodal_tokens: MultimodalSpecialTokens,
        data_iterators: dict[Modality, Iterator[Any]],
        discard_alpha_channel: bool = True,
        image_estimated_frames_iter: Optional[iter] = None,
        image_scaling_factor: float = 1.0,
        max_image_frames: int = 30,
        audio_sample_rate: Optional[int] = None,
    ) -> Tuple[List, List]:
        """
        load multimodal data parallelly using iterators.
        """
        futures = []
        task_info = []

        for text_part in text_parts:
            modality = multimodal_tokens.get_modality_of_token(text_part)
            if modality is not None:
                data_iterator = data_iterators.get(modality)
                if data_iterator is None:
                    raise ValueError(f"No data iterator found for token: {text_part}")

                try:
                    data = next(data_iterator)
                except StopIteration:
                    logger.warning(
                        f"Mismatch: More '{modality.name}' tokens found than corresponding data provided."
                    )
                    return futures, task_info

                frame_count_limit = None
                if modality == Modality.IMAGE and image_estimated_frames_iter:
                    try:
                        estimated_frames = next(image_estimated_frames_iter)
                        # Use the pre-calculated scaling factor and max frames
                        frame_count_limit = max(
                            1, int(estimated_frames * image_scaling_factor)
                        )
                        # Ensure we don't exceed the absolute max (redundant if scaling_factor handles it)
                        # frame_count_limit = min(frame_count_limit, max_image_frames)
                    except StopIteration:
                        raise ValueError(
                            "Mismatch between image tokens and estimated frame counts."
                        )

                with cpu_only_media_tasks(self._loads_on_cpu(data, modality)):
                    futures.append(
                        self.io_executor.submit(
                            self.__class__._load_single_item,
                            data,
                            modality,
                            frame_count_limit,
                            audio_sample_rate,
                            discard_alpha_channel,
                            **self._chosen_load_kwargs(
                                video_decode_device=self._video_decode_device,
                                gpu_image_decode=self._gpu_image_decode_override,
                            ),
                        )
                    )
                task_info.append((modality, data, frame_count_limit))

        for modality, iterator in data_iterators.items():
            try:
                next(iterator)
                logger.warning(
                    f"Warning: More {modality.name.lower()} data items provided than corresponding tokens found in the prompt."
                )
            except StopIteration:
                pass
            except Exception:
                pass

        return futures, task_info

    def _process_loaded_mm_data(self, modality, raw_data, result):
        images, videos, audios = [], [], []

        is_precomputed = self._is_preprocessed_input(raw_data)

        if modality == Modality.IMAGE:
            if is_precomputed:
                images.append(result)
            else:
                if isinstance(result, list):
                    images.extend(result)
                else:
                    images.append(result)
        elif modality == Modality.VIDEO:
            videos.append(result)
        elif modality == Modality.AUDIO:
            audios.append(result)

        return is_precomputed, images, videos, audios

    async def load_mm_data(
        self,
        prompt: str,
        multimodal_tokens: MultimodalSpecialTokens,
        image_data: Optional[list] = None,
        video_data: Optional[list] = None,
        audio_data: Optional[list] = None,
        return_text: Optional[bool] = True,
        discard_alpha_channel: bool = True,
        audio_sample_rate: Optional[int] = None,
        *,
        use_preprocess_cache: bool = True,
        content_hashes: Optional[Sequence[Optional[str]]] = None,
    ) -> BaseMultiModalProcessorOutput:
        BaseMultimodalProcessor.validate_mm_data(image_data, video_data, audio_data)

        input_ids = prompt if isinstance(prompt, list) else None
        if input_ids is not None and self._all_mm_data_is_preprocessed(
            image_data, video_data, audio_data
        ):
            # fast path for preprocessed data: early return
            return BaseMultiModalProcessorOutput(
                input_text="",
                input_ids=input_ids,
                images=list(image_data or []),
                videos=list(video_data or []),
                audios=list(audio_data or []),
            )

        multimodal_tokens_pattern = multimodal_tokens.get_combined_regex()
        if isinstance(prompt, list) and return_text:
            assert len(prompt) and isinstance(prompt[0], int)
            prompt = self._tokenizer.decode(prompt)
        else:
            prompt = prompt

        assert isinstance(prompt, str)
        # split text into list of normal text and special tokens
        text_parts = re.split(multimodal_tokens_pattern, prompt)

        cnt = {Modality.IMAGE: 0, Modality.VIDEO: 0, Modality.AUDIO: 0}
        for text_part in text_parts:
            modality = multimodal_tokens.get_modality_of_token(text_part)
            if modality is not None:
                cnt[modality] += 1

        n_image = len(image_data) if image_data else 0
        n_video = len(video_data) if video_data else 0
        n_audio = len(audio_data) if audio_data else 0

        if (
            use_preprocess_cache
            and cnt[Modality.IMAGE] == n_image
            and cnt[Modality.VIDEO] == 0
            and cnt[Modality.AUDIO] == 0
            and self._can_use_generic_image_cache(
                prompt=prompt,
                multimodal_tokens=multimodal_tokens,
                image_data=image_data,
                video_data=video_data,
                audio_data=audio_data,
                discard_alpha_channel=discard_alpha_channel,
            )
        ):
            artifacts = await self.prepare_media_artifacts(
                image_data,
                content_hashes=self._resolve_request_content_hashes(
                    image_data, content_hashes
                ),
                modality=Modality.IMAGE,
            )
            return BaseMultiModalProcessorOutput(
                images=artifacts,
                audios=[],
                videos=[],
                input_text=prompt,
                input_ids=input_ids,
            )

        # For MiniCPMO and MiniCPMV or multimodal_tokens not totally align, legacy show path
        if (
            self.skip_tokenizer_init
            or cnt[Modality.IMAGE] != n_image
            or cnt[Modality.VIDEO] != n_video
            or cnt[Modality.AUDIO] != n_audio
            or self.support_dynamic_frame_expansion
        ):
            return await self.legacy_load_mm_data(
                prompt=prompt,
                multimodal_tokens=multimodal_tokens,
                image_data=image_data,
                video_data=video_data,
                audio_data=audio_data,
                return_text=return_text,
                discard_alpha_channel=discard_alpha_channel,
                audio_sample_rate=audio_sample_rate,
                input_ids=input_ids,
            )
        # For models other than MiniCPMO and MiniCPMV,
        # totally align multimodal_tokens, fast path
        return await self.fast_load_mm_data(
            prompt=prompt,
            multimodal_tokens=multimodal_tokens,
            image_data=image_data,
            video_data=video_data,
            audio_data=audio_data,
            return_text=return_text,
            discard_alpha_channel=discard_alpha_channel,
            audio_sample_rate=audio_sample_rate,
            input_ids=input_ids,
        )

    async def fast_load_mm_data(
        self,
        prompt: str,
        multimodal_tokens: MultimodalSpecialTokens,
        image_data: Optional[list] = None,
        video_data: Optional[list] = None,
        audio_data: Optional[list] = None,
        return_text: Optional[bool] = True,
        discard_alpha_channel: bool = True,
        audio_sample_rate: Optional[int] = None,
        input_ids: Optional[Union[List[int], torch.Tensor]] = None,
    ) -> BaseMultiModalProcessorOutput:
        """
        A fast version of `load_mm_data` that loads multimodal data directly.
        This version does not scan the prompt to recognize tokens. It assumes
        that the caller has already aligned the tokens and data in a 1:1 manner.
        The behavior is as follows:
          1. It runs `_load_single_item` for all input data concurrently.
          2. It returns the loaded images, videos, and audios in their original order.
          3. It returns the input prompt as a string.
        """

        # Convert prompt into str
        if isinstance(prompt, list) and return_text:
            assert len(prompt) and isinstance(prompt[0], int)
            prompt_str = self._tokenizer.decode(prompt)
        else:
            assert isinstance(prompt, str)
            prompt_str = prompt

        images, videos, audios = await self._load_media_lists(
            image_data,
            video_data,
            audio_data,
            audio_sample_rate=audio_sample_rate,
            discard_alpha_channel=discard_alpha_channel,
            video_decode_device=self._video_decode_device,
            gpu_image_decode=self._gpu_image_decode_override,
        )

        return BaseMultiModalProcessorOutput(
            images=images,
            audios=audios,
            videos=videos,
            input_text=prompt_str,
            input_ids=input_ids,
        )

    async def legacy_load_mm_data(
        self,
        prompt: str,
        multimodal_tokens: MultimodalSpecialTokens,
        image_data: Optional[list] = None,
        video_data: Optional[list] = None,
        audio_data: Optional[list] = None,
        return_text: Optional[bool] = True,
        discard_alpha_channel: bool = True,
        audio_sample_rate: Optional[int] = None,
        input_ids: Optional[Union[List[int], torch.Tensor]] = None,
    ) -> BaseMultiModalProcessorOutput:
        """
        Each frame of video/image will be replaced by a single image token

        Args:
            multimodal_tokens (list[str]): list of special token which denoting a single multimodal data
                e.g. image token or audio token
            discard_alpha_channel: if True, discards the alpha channel in the returned images

        """

        multimodal_tokens_pattern = multimodal_tokens.get_combined_regex()
        if isinstance(prompt, list) and return_text:
            assert len(prompt) and isinstance(prompt[0], int)
            prompt = self._tokenizer.decode(prompt)
        else:
            prompt = prompt

        assert isinstance(prompt, str)
        # split text into list of normal text and special tokens
        text_parts = re.split(multimodal_tokens_pattern, prompt)
        # collect all data
        data_iterators = {}
        if multimodal_tokens.image_token and image_data:
            data_iterators[Modality.IMAGE] = iter(image_data)
        if multimodal_tokens.video_token and video_data:
            data_iterators[Modality.VIDEO] = iter(video_data)
        if multimodal_tokens.audio_token and audio_data:
            data_iterators[Modality.AUDIO] = iter(audio_data)

        # futures: the futures of loaded data
        # task_info: modality, raw_data, and other metadata of each data
        futures, task_info = self.submit_data_loading_tasks(
            text_parts=text_parts,
            multimodal_tokens=multimodal_tokens,
            data_iterators=data_iterators,
            discard_alpha_channel=discard_alpha_channel,
            audio_sample_rate=audio_sample_rate,
        )
        await wait_for_all(futures)
        task_info_iter = iter(task_info)
        futures_iter = iter(futures)

        # Process results
        images, videos, audios = [], [], []
        new_text_parts = []
        has_precomputed_input = False
        for text_part in text_parts:
            try:
                if multimodal_tokens_pattern.match(text_part):
                    modality, raw_data, frame_limit = next(task_info_iter)
                    result = await worker_result(next(futures_iter), futures)

                    is_precomputed, new_imgs, new_vids, new_auds = (
                        self._process_loaded_mm_data(modality, raw_data, result)
                    )

                    has_precomputed_input |= is_precomputed
                    images.extend(new_imgs)
                    videos.extend(new_vids)
                    audios.extend(new_auds)

                    if modality == Modality.IMAGE:
                        if is_precomputed:
                            new_text_parts += [text_part]
                        else:
                            count = len(new_imgs)
                            if count > 0:
                                new_text_parts += [
                                    multimodal_tokens.image_token
                                ] * count
                    elif modality == Modality.VIDEO:
                        # load as video
                        mm_tokens = (
                            text_part
                            if is_precomputed
                            else multimodal_tokens.video_token
                        )
                        new_text_parts += mm_tokens
                    elif modality == Modality.AUDIO:
                        # audio
                        mm_tokens = (
                            text_part
                            if is_precomputed
                            else multimodal_tokens.audio_token
                        )
                        new_text_parts += mm_tokens
                else:
                    # normal text
                    new_text_parts += [text_part]

            except StopIteration:
                # when precomputed_input is presented with multi-images, StopIteration is expected
                if has_precomputed_input:
                    new_text_parts += [text_part]
                    continue
                raise _placeholder_mismatch_error(
                    multimodal_tokens=multimodal_tokens,
                    text_parts=text_parts,
                    modality=multimodal_tokens.get_modality_of_token(text_part),
                    data_by_modality={
                        Modality.IMAGE: image_data,
                        Modality.VIDEO: video_data,
                        Modality.AUDIO: audio_data,
                    },
                ) from None
            except ValueError as e:
                raise ValueError(
                    f"An exception occurred while loading multimodal data: {e}"
                ) from e
            except Exception as e:
                raise RuntimeError(
                    f"An exception occurred while loading multimodal data: {e}"
                )
        return BaseMultiModalProcessorOutput(
            images=images,
            audios=audios,
            videos=videos,
            input_text="".join(new_text_parts),
            input_ids=input_ids,
        )

    @staticmethod
    def get_mm_items_offset(
        input_ids: torch.Tensor, mm_token_id: int
    ) -> List[Tuple[int, int]]:
        """
        Get a set of range for mm_items from input_ids
        Example:
            input_ids = [1, 2, 3, 3, 3, 4, 3, 3]
            mm_token_id = 3
            return result = [(2,4),(6,7)]
        """
        mask = input_ids == mm_token_id
        start_positions = (mask & ~torch.roll(mask, 1)).nonzero(as_tuple=True)[0]
        end_positions = (mask & ~torch.roll(mask, -1)).nonzero(as_tuple=True)[0]
        return list(zip(start_positions.tolist(), end_positions.tolist()))

    @staticmethod
    def get_mm_items_offset_by_pair(
        input_ids: torch.Tensor, mm_start_id: int, mm_end_id: int
    ) -> List[Tuple[int, int]]:
        indices_start = (input_ids == mm_start_id).nonzero(as_tuple=True)[0] + 1
        indices_end = (input_ids == mm_end_id).nonzero(as_tuple=True)[0] - 1

        return list(zip(indices_start.tolist(), indices_end.tolist()))

    def get_mm_item_offsets(
        self,
        input_ids: torch.Tensor,
        mm_tokens: MultimodalSpecialTokens,
        modality: Modality,
    ) -> List[Tuple[int, int]]:
        """Return placeholder offsets belonging to one modality.

        Processors that reuse one token ID for multiple modalities can override
        this method and use surrounding boundary tokens to disambiguate spans.
        """
        mm_token_id = mm_tokens.get_token_id_by_modality(modality)
        if mm_token_id is None:
            raise ValueError(f"No token id found for modality: {modality}")
        return self.get_mm_items_offset(input_ids, mm_token_id)

    def collect_mm_items_from_processor_output(
        self, data_dict: dict, modality: Modality = None
    ) -> List[MultimodalDataItem]:
        """
        Create mm_items from processor output.

        Initially creates one item per modality; these are later split into per-image/video items by get_new_expanded_mm_items.

        Note that the data_dict can be hf processor output, or passed via offline engine api

        Args:
            modality: if provided, force the data into a single MultimodalDataItem of that modality
        """

        # universal getter for data_dict
        get_data_value = (
            data_dict.get
            if hasattr(data_dict, "get")
            else lambda name, default=None: getattr(data_dict, name, default)
        )

        # decide explicitly-set modality
        explicit_modality = modality
        modality_value = get_data_value("modality")
        if explicit_modality is None and modality_value is not None:
            explicit_modality = (
                modality_value
                if isinstance(modality_value, Modality)
                else Modality.from_str(str(modality_value))
            )

        items: dict[Modality, MultimodalDataItem] = {}
        for attr_name, value in data_dict.items():
            if attr_name in (
                "input_ids",
                "format",
                "modality",
                "hash",
                "pad_value",
                "pad_values",
                "identity",
                "processor_fingerprint",
                "offsets",
            ):
                # metadata fields need explicit handling, skip generic item.set
                continue

            # Get modality for this attribute
            current_modality = explicit_modality or self.ATTR_NAME_TO_MODALITY.get(
                attr_name
            )

            if attr_name == "precomputed_embeddings":
                current_modality = current_modality or Modality.IMAGE

            if current_modality:
                # Create item if needed
                if current_modality not in items:
                    items[current_modality] = MultimodalDataItem(
                        modality=current_modality
                    )

                if attr_name in self.FEATURE_NAMES:
                    attr_name = "feature"

                items[current_modality].set(attr_name, value)

        # deal with metadata fields when data_dict is preprocessed input: convert from tensor to expected python types
        # the attribution of the metadata fields is only clear when number of MultimodalDataItem is 1
        if len(items) == 1:
            item = next(iter(items.values()))

            # adjust offset
            offsets = get_data_value("offsets")
            if offsets is not None:
                if isinstance(offsets, torch.Tensor):
                    offsets = offsets.detach().cpu().tolist()
                item.offsets = [(int(start), int(end)) for start, end in offsets]

            # adjust hash_value
            hash_value = get_data_value("hash")
            if hash_value is not None:
                if isinstance(hash_value, torch.Tensor):
                    hash_value = hash_value.item()
                item.hash = int(hash_value)
                pad_value = get_data_value("pad_value")
                if pad_value is not None:
                    if isinstance(pad_value, torch.Tensor):
                        pad_value = pad_value.item()
                    item.pad_value = int(pad_value)

        return list(items.values())

    def _process_and_collect_mm_items(
        self,
        input_text: str,
        images=None,
        audios=None,
        videos=None,
        processor=None,
        **kwargs,
    ) -> Tuple[List[MultimodalDataItem], torch.Tensor, dict]:
        """
        Helper method to process multimodal data and create mm_items in one step.

        Returns:
            Tuple of (created mm_items, input_ids)
        """
        if processor is not None:
            kwargs["processor"] = processor
        ret = self.process_mm_data(
            input_text=input_text,
            images=images,
            audios=audios,
            videos=videos,
            **kwargs,
        )

        input_ids = ret["input_ids"].flatten()
        collected_items = self.collect_mm_items_from_processor_output(ret)

        return collected_items, input_ids, ret

    @staticmethod
    def _ensure_input_ids_is_tensor(input_ids) -> Optional[torch.Tensor]:
        """make sure the input_ids is a flattened tensor"""
        if input_ids is None:
            return None
        if isinstance(input_ids, torch.Tensor):
            return input_ids.flatten().to(dtype=torch.long)
        return torch.tensor(input_ids, dtype=torch.long).flatten()

    @staticmethod
    def _move_feature_to_cpu(value):
        return move_feature_to_cpu(value)

    def _precompute_hashes_before_cpu_transfer(
        self, mm_items: List[MultimodalDataItem]
    ) -> None:
        if not self.precompute_hash_before_cpu_transfer:
            return
        self._feature_transport.precompute_hashes_before_cpu_transfer(mm_items)

    def resolve_image_token_counts(self, images: List) -> List[int]:
        """Per-image expanded token counts, computed without re-tokenizing.

        Default implementation uses the transformers in-tree convention
        ``_get_num_multimodal_tokens(image_sizes=...)`` (present on the in-tree
        VLM processors, e.g. Qwen-VL, Gemma3, GLM4V). Models whose processor
        does not implement it (e.g. Kimi) override this method.

        """
        return resolve_hf_image_token_counts(self._processor, images, self.image_config)

    @staticmethod
    def _expand_input_ids(
        original_ids: List[int],
        counts: List[int],
        placeholder_token_id: Optional[int],
    ) -> List[int]:
        """Rebuild final input_ids for a pre-tokenized (list[int]) prompt.

        Keep the user's ORIGINAL tokens verbatim and expand the i-th image
        placeholder into ``counts[i]`` copies of ``placeholder_token_id``. The HF
        processor's re-tokenization is discarded, so non-media tokens cannot
        drift.

        """
        if placeholder_token_id is None:
            raise ValueError("placeholder_token_id is not set for this processor")

        num_placeholders = sum(
            1 for token_id in original_ids if token_id == placeholder_token_id
        )
        if num_placeholders != len(counts):
            raise ValueError(
                f"prompt has {num_placeholders} image placeholder token(s) but "
                f"{len(counts)} image(s) were provided"
            )

        rebuilt: List[int] = []
        next_image_idx = 0
        for token_id in original_ids:
            if token_id == placeholder_token_id:
                rebuilt.extend([placeholder_token_id] * counts[next_image_idx])
                next_image_idx += 1
            else:
                rebuilt.append(token_id)
        return rebuilt

    def _can_use_generic_image_cache(
        self,
        *,
        prompt: str,
        multimodal_tokens: MultimodalSpecialTokens,
        image_data: Optional[list],
        video_data: Optional[list],
        audio_data: Optional[list],
        discard_alpha_channel: bool,
    ) -> bool:
        if (
            not self.generic_image_preprocess_cache
            or self.mm_preprocess_cache is None
            or not self.mm_preprocess_cache.enabled
            or not image_data
            or video_data
            or audio_data
            or self.skip_tokenizer_init
            or self.support_dynamic_frame_expansion
            or discard_alpha_channel != self.artifact_discard_alpha_channel
            or multimodal_tokens.image_token_id is None
            or any(
                item is None or self._is_preprocessed_input(item) for item in image_data
            )
        ):
            return False
        processor = self._processor
        if not isinstance(processor, ProcessorMixin):
            return False
        if "image_processor" not in processor.__dict__:
            return False
        if type(processor).replace_image_token is ProcessorMixin.replace_image_token:
            return False
        hf_image_token = _hf_processor_image_token(processor)
        if hf_image_token is None:
            return False
        # require an exact 1:1 placeholder match so already-expanded or
        # mismatched prompts stay on the legacy loader path
        return prompt.count(hf_image_token) == len(image_data)

    @staticmethod
    def _has_image_artifacts(base_output: BaseMultiModalProcessorOutput) -> bool:
        return (
            bool(base_output.images)
            and not base_output.videos
            and not base_output.audios
            and all(
                isinstance(item, ImagePreprocessArtifact) for item in base_output.images
            )
        )

    _SAFE_SPLICE_TEXT_KWARGS = frozenset(
        "return_tensors padding add_special_tokens truncation max_length "
        "return_attention_mask return_token_type_ids".split()
    )

    @staticmethod
    def _freeze_key(v: Any) -> Any:
        if v is None or isinstance(v, (bool, int, float, str, bytes)):
            return (type(v), v)
        if isinstance(v, (tuple, list)):
            return (type(v), tuple(BaseMultimodalProcessor._freeze_key(x) for x in v))
        if isinstance(v, Mapping):
            f = BaseMultimodalProcessor._freeze_key
            return (dict, tuple(sorted((str(k), f(x)) for k, x in v.items())))
        raise TypeError("unhashable")

    @staticmethod
    def _is_splice_safe_token(decoder: Mapping[int, Any], tid: int) -> bool:
        a = decoder.get(tid)
        return (
            a is not None
            and bool(getattr(a, "special", False))
            and not any(
                getattr(a, f, False)
                for f in ("lstrip", "rstrip", "single_word", "normalized")
            )
        )

    @staticmethod
    def _find_token_spans(
        ids: Sequence[int], target: int
    ) -> tuple[tuple[int, int], ...]:
        spans, start = [], -1
        for i, tid in enumerate(ids):
            if tid == target:
                start = i if start < 0 else start
            elif start >= 0:
                spans.append((start, i - 1))
                start = -1
        if start >= 0:
            spans.append((start, len(ids) - 1))
        return tuple(spans)

    def _merge_hf_processor_kwargs(
        self,
        processor: ProcessorMixin,
        tokenizer: Any,
        *,
        call_kwargs: Mapping[str, Any],
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        init_kw = (
            tokenizer.init_kwargs
            if isinstance(tokenizer, PreTrainedTokenizerBase)
            else {}
        )
        key = None
        if processor is self._processor and tokenizer is self._tokenizer:
            try:
                key = (self._freeze_key(call_kwargs), self._freeze_key(init_kw))
            except TypeError:
                pass
        cache = self.__dict__.get("_hf_merged_kwargs_cache")
        if key is not None and cache is not None and key in cache:
            return tuple(_copy_metadata_containers(d) for d in cache[key])

        merged = processor._merge_kwargs(
            processor.valid_processor_kwargs,
            tokenizer_init_kwargs=init_kw,
            **call_kwargs,
        )
        img_kw, txt_kw = dict(merged["images_kwargs"]), dict(merged["text_kwargs"])
        # Lfm2VlProcessor.__call__ moves use_image_special_tokens to images_kwargs
        if "use_image_special_tokens" in txt_kw:
            img_kw["use_image_special_tokens"] = txt_kw.pop("use_image_special_tokens")
        elif "use_image_special_tokens" in merged:
            img_kw["use_image_special_tokens"] = merged["use_image_special_tokens"]
        txt_kw.pop("return_mm_token_type_ids", None)
        txt_kw.pop("return_text_replacement_offsets", None)
        if key is not None:
            cache = self.__dict__.setdefault("_hf_merged_kwargs_cache", {})
            if len(cache) >= 64:
                cache.clear()
            cache[key] = (
                _copy_metadata_containers(img_kw),
                _copy_metadata_containers(txt_kw),
            )
        return img_kw, txt_kw

    def _analyze_generic_replacement(self, replacement: str, tokenizer: Any):
        """Analyze and memoize one HF image replacement string's token structure."""
        img_tid = self.mm_tokens.image_token_id
        key = (img_tid, replacement) if tokenizer is self._tokenizer else None
        cache = self.__dict__.get("_generic_replacement_cache")
        if key is not None and cache is not None and key in cache:
            return cache[key]

        rep_ids = tokenizer.encode(replacement, add_special_tokens=False)
        if (
            type(self).get_mm_item_offsets
            is BaseMultimodalProcessor.get_mm_item_offsets
            and img_tid is not None
        ):
            offsets = self._find_token_spans(rep_ids, img_tid)
        else:
            # pad with sentinels so torch.roll detects spans filling all of rep_ids
            raw = self.get_mm_item_offsets(
                torch.tensor([-1, *rep_ids, -1], dtype=torch.long),
                self.mm_tokens,
                Modality.IMAGE,
            )
            offsets = tuple((s - 1, e - 1) for s, e in raw)

        runs = len(offsets)
        # only record num_image_tokens when one run spans the entire replacement
        num_tokens = (
            len(rep_ids) if runs == 1 and offsets[0] == (0, len(rep_ids) - 1) else None
        )
        dec = getattr(tokenizer, "added_tokens_decoder", None)
        splice_ids = (
            tuple(rep_ids)
            if rep_ids
            and getattr(tokenizer, "is_fast", False)
            and isinstance(dec, Mapping)
            and all(self._is_splice_safe_token(dec, t) for t in rep_ids)
            and "".join(dec[t].content for t in rep_ids) == replacement
            else None
        )
        res = (runs, num_tokens, splice_ids, offsets)
        if key is not None:
            cache = self.__dict__.setdefault("_generic_replacement_cache", {})
            if len(cache) >= 512:
                cache.clear()
            cache[key] = res
        return res

    def _run_with_gpu_oom_cpu_fallback(
        self,
        run_on_device: Callable[[Optional[str]], Any],
        *,
        processor_device: Optional[str],
        num_images: int,
    ) -> tuple[Any, bool]:
        """Run image preprocessing inside the CUDA pool with CPU fallback on OOM."""
        retried_on_cpu = False

        def run_once(device: Optional[str]):
            with self._temporary_fast_processor_cuda_pool(device):
                return run_on_device(device)

        def run_cpu_fallback():
            nonlocal retried_on_cpu
            retried_on_cpu = True
            return run_once("cpu")

        result = retry_on_cpu_after_gpu_oom(
            lambda: run_once(processor_device),
            run_cpu_fallback,
            device=processor_device if self.retry_on_cpu_after_gpu_oom else None,
            what=f"Multimodal preprocessing of {num_images} image(s)",
        )
        return result, retried_on_cpu

    def _finalize_cached_image_items(
        self,
        artifacts: Sequence[ImagePreprocessArtifact],
        offsets: Sequence[tuple[int, int]],
    ) -> list[MultimodalDataItem]:
        """Build request-owned items from artifacts and prepare them for transport."""
        mm_items = build_image_mm_items(artifacts, offsets)
        self._bind_cache_namespaces(mm_items)
        if self._feature_transport.use_cuda_ipc:
            with self._inline_base_gpu_context():
                return self._prepare_mm_items_for_transport(mm_items)
        return self._prepare_mm_items_for_transport(mm_items)

    def prepare_artifact_batch(
        self,
        entries: Sequence[MediaArtifactInput],
        *,
        processor: Any = None,
    ) -> list[ImagePreprocessArtifact]:
        """Preprocess image cache misses for standard HF ``ProcessorMixin`` VLMs.

        1. Run ``processor._process_images`` once across all misses using the
           same device selection, CUDA pool, and OOM CPU retry as uncached calls.
        2. Split and postprocess per-image items through the processor's own
           ``collect_mm_items_from_processor_output``, ``get_new_expanded_mm_items``,
           and ``_postprocess_mm_items_before_transport`` hooks.
        3. Package each image into a cache-safe ``ImagePreprocessArtifact`` with
           detached CPU storage and deterministic ``feature_hash``.
        """
        if not entries:
            return []
        processor, tokenizer = self._resolve_processor(processor)
        if not isinstance(processor, ProcessorMixin):
            raise NotImplementedError(
                f"{type(self).__name__} requires a transformers ProcessorMixin "
                "or a model-specific prepare_artifact_batch override"
            )
        images = [entry.media for entry in entries]
        call_kwargs: dict[str, Any] = {"padding": True, "return_tensors": "pt"}
        if self.image_config:
            call_kwargs["images_kwargs"] = dict(self.image_config)
        processor_device = self._processor_call_device(processor, has_videos=False)
        if processor_device is not None:
            call_kwargs["device"] = processor_device
        images_kwargs, _ = self._merge_hf_processor_kwargs(
            processor, tokenizer, call_kwargs=call_kwargs
        )
        images_kwargs["return_tensors"] = "pt"

        def run_images(device: Optional[str]):
            run_kwargs = (
                {**images_kwargs, "device": device}
                if device is not None
                else images_kwargs
            )
            processed, replacements = processor._process_images(images, **run_kwargs)
            self._move_processor_output_to_cpu(processed)
            return processed, replacements

        (processed_images, replacements), retried_on_cpu = (
            self._run_with_gpu_oom_cpu_fallback(
                run_images,
                processor_device=images_kwargs.get("device"),
                num_images=len(images),
            )
        )
        if len(replacements) != len(entries):
            raise RuntimeError(
                f"HF _process_images returned {len(replacements)} replacements "
                f"for {len(entries)} images"
            )
        unused = processor.unused_input_names
        if unused:
            processed_images = {
                k: v for k, v in processed_images.items() if k not in unused
            }
        return self._build_generic_image_artifacts(
            entries=entries,
            images=images,
            processed_images=processed_images,
            replacements=replacements,
            tokenizer=tokenizer,
            cacheable=not retried_on_cpu,
        )

    def _build_generic_image_artifacts(
        self,
        *,
        entries: Sequence[MediaArtifactInput],
        images: list[Any],
        processed_images: Mapping[str, Any],
        replacements: Sequence[str],
        tokenizer: Any,
        cacheable: bool,
    ) -> list[ImagePreprocessArtifact]:
        runs_per_image: list[int] = []
        token_counts: list[Optional[int]] = []
        splice_token_ids: list[Optional[tuple[int, ...]]] = []
        for replacement in replacements:
            runs, token_count, splice_ids, _ = self._analyze_generic_replacement(
                replacement, tokenizer
            )
            runs_per_image.append(runs)
            token_counts.append(token_count)
            splice_token_ids.append(splice_ids)

        synthetic_offsets = [(idx, idx) for idx in range(sum(runs_per_image))]
        collected = self.collect_mm_items_from_processor_output(dict(processed_images))
        for item in collected:
            if item.offsets is None and item.modality == Modality.IMAGE:
                item.offsets = list(synthetic_offsets)
        expanded = self._expand_mm_items(collected)
        finalized = [
            item
            for item in self._postprocess_mm_items_before_transport(
                expanded, images=images
            )
            if item.modality == Modality.IMAGE
        ]

        if len(finalized) == len(entries):
            grouped = [[item] for item in finalized]
        elif len(finalized) == sum(runs_per_image):
            grouped = []
            cursor = 0
            for count in runs_per_image:
                grouped.append(finalized[cursor : cursor + count])
                cursor += count
        else:
            raise RuntimeError(
                f"Cannot map {len(finalized)} processed image items back to "
                f"{len(entries)} images (runs_per_image={runs_per_image})"
            )

        max_cache_bytes = self.mm_preprocess_cache.max_size_bytes
        return [
            build_image_artifact(
                entry,
                [
                    (
                        item.feature,
                        item.model_specific_data,
                        len(item.offsets) if item.offsets else 1,
                    )
                    for item in entry_items
                ],
                max_cache_size_bytes=max_cache_bytes,
                replacement_text=replacement,
                num_image_tokens=token_count,
                replacement_token_ids=rep_ids,
                cacheable=cacheable,
            )
            for entry, entry_items, replacement, token_count, rep_ids in zip(
                entries, grouped, replacements, token_counts, splice_token_ids
            )
        ]

    def _try_splice_generic_input_ids(
        self,
        *,
        processor: ProcessorMixin,
        tokenizer: Any,
        base_output: BaseMultiModalProcessorOutput,
        mm_tokens: MultimodalSpecialTokens,
        artifacts: Sequence[ImagePreprocessArtifact],
        text_kwargs: Mapping[str, Any],
    ) -> Optional[tuple[torch.Tensor, list[tuple[int, int]]]]:
        """Splice cached special-token replacement IDs without retokenizing placeholders."""
        img_tid = mm_tokens.image_token_id
        dec = getattr(tokenizer, "added_tokens_decoder", None)
        hf_tok = _hf_processor_image_token(processor)
        if (
            img_tid is None
            or img_tid != self.mm_tokens.image_token_id
            or hf_tok is None
            or not getattr(tokenizer, "is_fast", False)
            or not isinstance(dec, Mapping)
            or type(processor).get_text_with_replacements
            is not ProcessorMixin.get_text_with_replacements
            or type(self).get_mm_item_offsets
            is not BaseMultimodalProcessor.get_mm_item_offsets
            or not (set(text_kwargs) <= self._SAFE_SPLICE_TEXT_KWARGS)
            or text_kwargs.get("truncation")
            or text_kwargs.get("max_length") is not None
            or text_kwargs.get("padding") == "max_length"
            or not all(a.replacement_token_ids is not None for a in artifacts)
        ):
            return None
        ph_id = tokenizer.convert_tokens_to_ids(hf_tok)
        if (
            not isinstance(ph_id, int)
            or not self._is_splice_safe_token(dec, ph_id)
            or dec[ph_id].content != hf_tok
        ):
            return None

        use_ids = (
            ph_id == img_tid
            and envs.SGLANG_MM_AVOID_RETOKENIZE.get()
            and not self.preserve_processor_input_ids
            and isinstance(base_output.input_ids, list)
            and all(a.num_image_tokens is not None for a in artifacts)
        )
        base_ids = (
            base_output.input_ids
            if use_ids
            else tokenizer.encode(
                base_output.input_text,
                add_special_tokens=bool(text_kwargs.get("add_special_tokens", True)),
            )
        )
        if (
            not isinstance(base_ids, list)
            or base_ids.count(ph_id) != len(artifacts)
            or (ph_id != img_tid and img_tid in base_ids)
        ):
            return None

        spliced: list[int] = []
        offsets: list[tuple[int, int]] = []
        adjacent_merge = False
        art_it = iter(artifacts)
        for tid in base_ids:
            if tid != ph_id:
                spliced.append(tid)
                continue
            art = next(art_it)
            base = len(spliced)
            spliced.extend(art.replacement_token_ids)
            for s, e in self._analyze_generic_replacement(
                art.replacement_text, tokenizer
            )[3]:
                if offsets and offsets[-1][1] + 1 >= base + s:
                    adjacent_merge = True
                offsets.append((base + s, base + e))

        input_ids = torch.tensor(spliced, dtype=torch.long)
        if adjacent_merge:
            offsets = self.get_mm_item_offsets(input_ids, mm_tokens, Modality.IMAGE)
        return input_ids, offsets

    def _compose_generic_image_artifacts(
        self,
        base_output: BaseMultiModalProcessorOutput,
        mm_tokens: MultimodalSpecialTokens,
        *,
        processor: Any = None,
        **kwargs,
    ) -> Tuple[List[MultimodalDataItem], torch.Tensor, dict]:
        processor, tokenizer = self._resolve_processor(processor)
        artifacts: list[ImagePreprocessArtifact] = list(base_output.images)
        replacements = [artifact.replacement_text for artifact in artifacts]
        if any(r is None for r in replacements):
            raise RuntimeError(
                "Generic image artifact composition requires replacement_text"
            )

        call_kwargs: dict[str, Any] = {"padding": False, "return_tensors": "pt"}
        if "add_special_tokens" in kwargs:
            call_kwargs["add_special_tokens"] = kwargs["add_special_tokens"]
        elif self._prompt_starts_with_added_bos(
            tokenizer=tokenizer, input_text=base_output.input_text
        ):
            call_kwargs["add_special_tokens"] = False
        _, text_kwargs = self._merge_hf_processor_kwargs(
            processor, tokenizer, call_kwargs=call_kwargs
        )
        spliced = self._try_splice_generic_input_ids(
            processor=processor,
            tokenizer=tokenizer,
            base_output=base_output,
            mm_tokens=mm_tokens,
            artifacts=artifacts,
            text_kwargs=text_kwargs,
        )
        if spliced is not None:
            input_ids, all_offsets = spliced
            return (
                self._finalize_cached_image_items(artifacts, all_offsets),
                input_ids,
                {},
            )

        expanded_texts, _ = processor.get_text_with_replacements(
            [base_output.input_text], replacements
        )
        input_ids = tokenizer(expanded_texts, **text_kwargs)["input_ids"].flatten()

        if (
            envs.SGLANG_MM_AVOID_RETOKENIZE.get()
            and not self.preserve_processor_input_ids
            and isinstance(base_output.input_ids, list)
            and mm_tokens.image_token_id is not None
            and all(artifact.num_image_tokens is not None for artifact in artifacts)
        ):
            counts = [artifact.num_image_tokens for artifact in artifacts]
            placeholder_count = int(
                (input_ids == mm_tokens.image_token_id).sum().item()
            )
            if placeholder_count == sum(counts):
                try:
                    input_ids = torch.tensor(
                        self._expand_input_ids(
                            base_output.input_ids, counts, mm_tokens.image_token_id
                        ),
                        dtype=input_ids.dtype,
                    )
                except ValueError as e:
                    logger.warning(
                        f"Due to {e}, falling back to decode+retokenize, which may change prompt length (token drift)."
                    )

        all_offsets = self.get_mm_item_offsets(
            input_ids=input_ids,
            mm_tokens=mm_tokens,
            modality=Modality.IMAGE,
        )
        mm_items = self._finalize_cached_image_items(artifacts, all_offsets)
        # generic opted-in callers consume mm_items and input_ids directly;
        # skipping aggregate BatchFeature concatenation avoids mixed-device cat
        # across warm CPU hits and fresh CUDA misses under cuda_ipc
        return mm_items, input_ids, {}

    def process_and_combine_mm_data(
        self,
        base_output: BaseMultiModalProcessorOutput,
        mm_tokens: MultimodalSpecialTokens,
        processor=None,
        **kwargs,
    ) -> Tuple[List[MultimodalDataItem], torch.Tensor, dict]:
        """
        Process multimodal data and return the combined multimodal items and input_ids.
        Supports mixed modalities (images and audio in the same request).

        Returns:
            Tuple of (list of mm_items, input_ids)
        """
        if self._has_image_artifacts(base_output):
            return self._compose_generic_image_artifacts(
                base_output, mm_tokens, processor=processor, **kwargs
            )

        processor_override = processor
        processor, tokenizer = self._resolve_processor(processor)

        # Collect all items and categorize them
        all_loaded_data = base_output.organize_results()
        # Handle text-only case
        if not all_loaded_data:
            input_ids = tokenizer(
                base_output.input_text,
                return_tensors="pt",
                add_special_tokens=kwargs.get("add_special_tokens", True),
            ).input_ids.flatten()
            return [], input_ids, {}

        dict_items, raw_images, raw_audios, raw_videos = [], [], [], []
        for modality, item in all_loaded_data:
            if isinstance(item, dict):
                dict_items.append((modality, item))
            elif modality == Modality.IMAGE:
                raw_images.append(item)
            elif modality == Modality.AUDIO:
                raw_audios.append(item)
            elif modality == Modality.VIDEO:
                raw_videos.append(item)
            else:
                raise ValueError(f"Unknown multimodal item type: {type(item)}")
        # Process items and get input_ids
        all_collected_items: list[MultimodalDataItem] = []
        input_ids = None
        # Handle raw items (need processing)
        if raw_images or raw_audios or raw_videos:
            if processor_override is not None:
                kwargs["processor"] = processor
            collected_items, input_ids, ret = self._process_and_collect_mm_items(
                input_text=base_output.input_text,
                images=raw_images,
                audios=raw_audios,
                videos=raw_videos,
                **kwargs,
            )
            all_collected_items = collected_items

            # When SGLANG_MM_AVOID_RETOKENIZE is on, keep the user's exact tokens to avoid retokenize drift.
            # Drift happens when Retokenization is not identity: Decode(X) => String => Re-tokenize => Y, X != Y.
            if (
                envs.SGLANG_MM_AVOID_RETOKENIZE.get()
                and not self.preserve_processor_input_ids
                and base_output.input_ids is not None
                and input_ids is not None
                and raw_images
                and not raw_audios
                and not raw_videos
            ):
                assert isinstance(base_output.input_ids, list), (
                    f"expected list[int] input_ids, got {type(base_output.input_ids)}"
                )
                try:
                    counts = self.resolve_image_token_counts(raw_images)
                    image_placeholder_token_id = mm_tokens.image_token_id
                    if image_placeholder_token_id is None:
                        raise ValueError(
                            "image placeholder token id is not set for this processor"
                        )
                    processor_placeholder_count = int(
                        (input_ids == image_placeholder_token_id).sum().item()
                    )
                    if processor_placeholder_count != sum(counts):
                        raise ValueError(
                            "processor image placeholder count mismatch: "
                            f"processor={processor_placeholder_count}, "
                            f"resolved={sum(counts)}"
                        )
                    input_ids = torch.tensor(
                        self._expand_input_ids(
                            base_output.input_ids,
                            counts,
                            image_placeholder_token_id,
                        ),
                        dtype=input_ids.dtype,
                    )
                except Exception as e:
                    logger.warning(
                        f"Due to {e}, falling back to decode+retokenize, which may change prompt length (token drift)."
                    )
        else:
            ret = None

        # Handle dict items (processed or precomputed)
        dict_ret = None
        for modality, dict_item in dict_items:
            input_format = self._get_preprocessed_input_format(dict_item)
            if input_format is not None and dict_ret is None:
                dict_ret = dict_item
            if input_format == MultimodalInputFormat.PROCESSOR_OUTPUT:
                items = self.collect_mm_items_from_processor_output(dict_item)
                for item in items:
                    item.format = MultimodalInputFormat.PROCESSOR_OUTPUT
                all_collected_items.extend(items)
            elif input_format == MultimodalInputFormat.PRECOMPUTED_EMBEDDING:
                dict_item = dict(dict_item)
                feature = dict_item.pop("feature")
                all_collected_items.append(
                    MultimodalDataItem(
                        modality=modality,
                        feature=feature,
                        format=MultimodalInputFormat.PRECOMPUTED_EMBEDDING,
                        offsets=dict_item.pop("offsets", None),
                        # Legacy hint; actual tensor contents determine cache identity.
                        hash=dict_item.pop("hash", None),
                        model_specific_data=dict_item,
                    )
                )
        # Fallback tokenization if no raw items were processed
        if ret is None and dict_ret is not None:
            ret = dict_ret

        if input_ids is None:
            input_ids = self._ensure_input_ids_is_tensor(base_output.input_ids)

        if input_ids is None:
            for _, dict_item in dict_items:
                input_ids = self._ensure_input_ids_is_tensor(dict_item.get("input_ids"))
                if input_ids is not None:
                    break

        if input_ids is None:
            input_ids = tokenizer(
                base_output.input_text,
                return_tensors="pt",
                add_special_tokens=kwargs.get("add_special_tokens", True),
            ).input_ids.flatten()

        # Add offsets to all items
        for mm_item in all_collected_items:
            if mm_item.offsets is not None:
                continue
            mm_item.offsets = self.get_mm_item_offsets(
                input_ids=input_ids,
                mm_tokens=mm_tokens,
                modality=mm_item.modality,
            )

        # Split bundled items into per-image/video items for better cache granularity
        all_collected_items = self._expand_mm_items(all_collected_items)
        all_collected_items = self._finalize_mm_items(
            all_collected_items,
            images=base_output.images,
        )

        return all_collected_items, input_ids, ret

    @staticmethod
    def _expand_mm_items(
        mm_items: List[MultimodalDataItem],
    ) -> List[MultimodalDataItem]:
        # break import cycle: mm_utils -> mm_schedule -> evs_module -> base_processor
        from sglang.srt.managers.mm_utils import get_new_expanded_mm_items

        return get_new_expanded_mm_items(mm_items)

    def _finalize_mm_items(
        self,
        mm_items: List[MultimodalDataItem],
        *,
        images: Optional[List[Any]],
    ) -> List[MultimodalDataItem]:
        mm_items = self._postprocess_mm_items_before_transport(
            mm_items,
            images=images,
        )

        for item in mm_items:
            if item.format in (
                MultimodalInputFormat.PROCESSOR_OUTPUT,
                MultimodalInputFormat.PRECOMPUTED_EMBEDDING,
            ):
                item.set_pad_value()

        self._precompute_hashes_before_cpu_transfer(mm_items)
        return self._prepare_mm_items_for_transport(mm_items)

    def _postprocess_mm_items_before_transport(
        self,
        mm_items: List[MultimodalDataItem],
        *,
        images: Optional[List[Any]],
    ) -> List[MultimodalDataItem]:
        """Bind model configuration before optional model-specific reshaping."""
        for item in mm_items:
            if item.modality in (Modality.IMAGE, Modality.VIDEO):
                item.feature = self._cast_pixel_values(item.feature)
        self._bind_cache_namespaces(mm_items)
        return mm_items

    def _bind_cache_namespaces(self, mm_items: List[MultimodalDataItem]) -> bool:
        if self.processor_fingerprint is None:
            self.processor_fingerprint = build_processor_fingerprint(
                self, self.hf_config
            )
        changed = False
        for item in mm_items:
            changed |= item.bind_processor_fingerprint(self.processor_fingerprint)
        return changed

    @property
    def supports_causal_media_prefix(self) -> bool:
        if not self.causal_media_prefix_models:
            return False
        return supports_causal_media_architectures(
            getattr(self.hf_config, "architectures", None),
            processor_models=self.causal_media_prefix_models,
        )

    def finalize_cache_identities(self, output: MultimodalProcessorOutput) -> None:
        """Common frontend boundary, including model-specific processor paths."""
        output.causal_media_prefix = self.supports_causal_media_prefix and all(
            item.modality in self.causal_media_prefix_modalities
            for item in output.mm_items
        )
        preprocess_cache_enabled = (
            self.mm_preprocess_cache.enabled
            if self.mm_preprocess_cache is not None
            else None
        )
        if should_skip_mm_content_hash(
            preprocess_cache_enabled=preprocess_cache_enabled
        ):
            # assign unique ids on the frontend so all TP/PP ranks share identical pad values
            if self.processor_fingerprint is None:
                self.processor_fingerprint = build_processor_fingerprint(
                    self, self.hf_config
                )
            for item in output.mm_items:
                if item.identity is None:
                    if item.processor_fingerprint is None:
                        item.processor_fingerprint = self.processor_fingerprint
                    item.set_identity(next_uncached_identity())
        if (
            self._bind_cache_namespaces(output.mm_items)
            and output.padded_input_ids is not None
        ):
            output.padded_input_ids = output.build_padded_input_ids(
                output.input_ids, output.mm_items
            )

    def _prepare_mm_items_for_transport(
        self, mm_items: List[MultimodalDataItem]
    ) -> List[MultimodalDataItem]:
        return self._feature_transport.prepare_mm_items_for_transport(mm_items)

    async def process_and_combine_mm_data_async(
        self,
        base_output: BaseMultiModalProcessorOutput,
        mm_tokens: MultimodalSpecialTokens,
        **kwargs,
    ) -> Tuple[List[MultimodalDataItem], torch.Tensor, dict]:
        """Run multimodal preprocessing without blocking the event loop."""
        # Precomputed inputs and cached image artifacts skip the GPU processor;
        # selecting a GPU would open a context unnecessarily.
        on_cpu = self._inputs_are_preprocessed(base_output) or (
            self._has_image_artifacts(base_output)
            and not self._feature_transport.use_cuda_ipc
        )
        if self.mm_processor_executor is None:
            # Inline, this runs on the event-loop thread, which stays on cuda:0.
            with nullcontext() if on_cpu else self._on_base_gpu():
                return self.process_and_combine_mm_data(
                    base_output, mm_tokens, **kwargs
                )

        with cpu_only_media_tasks(on_cpu):
            return await self.mm_processor_executor.run(
                self.process_and_combine_mm_data,
                base_output,
                mm_tokens,
                **kwargs,
            )

    @classmethod
    def _inputs_are_preprocessed(cls, base_output: BaseMultiModalProcessorOutput):
        items = [
            *(base_output.images or []),
            *(base_output.videos or []),
            *(base_output.audios or []),
        ]
        return bool(items) and all(cls._is_preprocessed_input(item) for item in items)


def _init_audio_tokens(
    processor,
    hf_processor,
    *,
    start_token: str = "<|audio_bos|>",
    audio_token: str = "<|AUDIO|>",
    end_token: str = "<|audio_eos|>",
    token_regex: str = r"<\|audio_bos\|>(?:<\|AUDIO\|>)+<\|audio_eos\|>",
) -> None:
    processor.AUDIO_TOKEN = start_token + audio_token + end_token
    processor.AUDIO_TOKEN_REGEX = re.compile(token_regex)
    tokenizer = processor._processor.tokenizer
    processor.audio_start_id = tokenizer.convert_tokens_to_ids(start_token)
    processor.audio_token_id = tokenizer.convert_tokens_to_ids(audio_token)
    processor.audio_end_id = tokenizer.convert_tokens_to_ids(end_token)
    processor.mm_tokens = MultimodalSpecialTokens(
        audio_token=processor.AUDIO_TOKEN,
        audio_token_regex=processor.AUDIO_TOKEN_REGEX,
        audio_token_id=processor.audio_token_id,
    ).build(hf_processor)


class AudioTranscriptionMixin:
    def _build_transcription_prompt(self, input_text) -> str:
        """Render one audio span when /v1/audio/transcriptions supplies no prompt."""
        if isinstance(input_text, list):
            input_text = (
                self._processor.tokenizer.decode(input_text) if input_text else ""
            )
        if input_text and input_text.strip():
            return input_text
        return self._processor.apply_chat_template(
            self._TRANSCRIPTION_CONVERSATION,
            add_generation_prompt=True,
            tokenize=False,
        )
