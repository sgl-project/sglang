import asyncio
import concurrent.futures
import contextvars
import threading
import time
import weakref
from contextlib import asynccontextmanager, contextmanager
from typing import Any, AsyncIterator, List, Optional, Tuple

import torch

from sglang.srt.multimodal.media_budget import (
    MediaThreadPool,
    cpu_only_media_tasks,
    wait_for_all,
    worker_result,
)
from sglang.srt.multimodal.media_errors import media_load_error
from sglang.srt.multimodal.media_io import (
    CLIENT_MEDIA_EXCEPTIONS,
    GPUImageDecodeMode,
    configure_worker_media_policy,
    load_audio,
    load_image,
    load_video,
    smart_to_rgb,
)
from sglang.srt.multimodal.modality import Modality, MultimodalInputFormat
from sglang.srt.multimodal.processors.executor import MultimodalProcessorExecutor
from sglang.srt.multimodal.serving_preprocessing import (
    get_vision_spatial_merge_size,
    uses_default_hf_image_token_counts,
    validate_image_merge_size,
)
from sglang.srt.multimodal.transport.host_copy import move_feature_to_cpu
from sglang.srt.utils import logger
from sglang.srt.utils.video_decoder import VideoDecoderWrapper


def _tokenizer_of(processor):
    """The tokenizer reached from an HF processor.

    Some processors (e.g. InternVL) are handed a tokenizer directly as their
    ``_processor`` rather than one that wraps a tokenizer. Every path that
    resolves a tokenizer -- construction and per-worker processor clones alike --
    goes through here, so a clone cannot resolve differently from the original.
    """
    return processor.tokenizer if hasattr(processor, "tokenizer") else processor


def _close_video_decoder(video):
    if isinstance(video, VideoDecoderWrapper):
        # One failed close must not leak the rest or hide the request's error.
        try:
            video.close()
        except Exception:
            logger.warning("Failed to close a video decoder", exc_info=True)


async def _wait_for_media_loads(
    group: List[concurrent.futures.Future],
    prompt: Optional[concurrent.futures.Future] = None,
) -> None:
    if prompt is None:
        await wait_for_all(group)
        return
    if prompt.done():
        prompt.result()
        await wait_for_all(group)
        return
    if any(not f.done() for f in group) and not any(
        f.done() and not f.cancelled() and f.exception() is not None for f in group
    ):
        # Let prompt encoding overlap preprocessing, but wake media waits if it fails.
        abort = concurrent.futures.Future()
        remaining = len(group)
        lock = threading.Lock()

        def on_media_done(_future):
            nonlocal remaining
            with lock:
                remaining -= 1
                done = remaining == 0
            if done:
                try:
                    abort.set_result(None)
                except concurrent.futures.InvalidStateError:
                    pass

        def on_prompt_done(future):
            if not future.cancelled() and future.exception() is not None:
                try:
                    abort.set_exception(RuntimeError())
                except concurrent.futures.InvalidStateError:
                    pass

        for future in group:
            future.add_done_callback(on_media_done)
        prompt.add_done_callback(on_prompt_done)
        try:
            await wait_for_all([*group, abort])
        finally:
            if not abort.cancel() and not abort.cancelled():
                abort.exception()
    if prompt.done():
        prompt.result()


class _FastProcessorCudaPools:
    """CUDA pools for fast-processor temporaries, reused across calls.

    A pool serves one thread at a time. Pools are destroyed only while no thread
    is inside one: each pool once idle for `idle_release_s`, and every pool of a
    device after a call on it fails.
    """

    def __init__(self, *, idle_release_s: float):
        self._idle_release_s = idle_release_s
        self._lock = threading.Lock()
        # (pool, monotonic time it went idle), most recently returned last.
        self._idle_pools: dict[torch.device, list] = {}
        self._failed_devices: set[torch.device] = set()
        self._num_in_use = 0
        self._release_timer: Optional[threading.Timer] = None

    @contextmanager
    def use(self, device: torch.device):
        if device.index is None:
            # The timer frees pools on its own thread, where a bare "cuda" is cuda:0.
            device = torch.device(device.type, torch.cuda.current_device())
        with self._lock:
            self._num_in_use += 1
            # No local may keep an idle entry: a release drops the last reference
            # inside the pool's device guard.
            pool = (
                self._idle_pools[device].pop()[0]
                if self._idle_pools.get(device)
                else None
            )
        failed = True
        try:
            if pool is None:
                with torch.cuda.device(device):
                    pool = torch.cuda.MemPool()
            with torch.cuda.use_mem_pool(pool, device=device):
                yield
            failed = False
        finally:
            with self._lock:
                self._num_in_use -= 1
                if pool is not None:
                    self._idle_pools.setdefault(device, []).append(
                        (pool, time.monotonic())
                    )
                    # The traceback keeps this frame.
                    pool = None
                if failed:
                    # A failed call, often a GPU OOM retried on CPU, must not
                    # leave memory cached here while the retry and the
                    # scheduler run.
                    self._failed_devices.add(device)
                if not self._num_in_use and (
                    self._failed_devices or self._release_timer is None
                ):
                    self._release_due_pools()
                    if self._release_timer is None and self._idle_pools:
                        self._start_release_timer()

    def _release_due_pools(self) -> None:
        """Only while no thread is inside a pool: #36706 aborted on ROCm when a
        pool was destroyed while another thread was inside one."""
        cutoff = time.monotonic() - self._idle_release_s
        due = {}
        for device, idle in self._idle_pools.items():
            keep = device not in self._failed_devices
            pools = [pool for pool, since in idle if not (keep and since > cutoff)]
            if pools:
                due[device] = pools
            idle[:] = [entry for entry in idle if keep and entry[1] > cutoff]
        self._idle_pools = {
            device: idle for device, idle in self._idle_pools.items() if idle
        }
        self._failed_devices.clear()
        _free_pools(due)

    def _start_release_timer(self) -> None:
        oldest = min(since for idle in self._idle_pools.values() for _, since in idle)
        delay_s = oldest + self._idle_release_s - time.monotonic()
        self._release_timer = threading.Timer(max(delay_s, 0.0), self._release_if_idle)
        self._release_timer.daemon = True
        self._release_timer.start()

    def _release_if_idle(self) -> None:
        with self._lock:
            self._release_timer = None
            # Otherwise the last call to leave its pool releases what is due.
            if not self._num_in_use:
                self._release_due_pools()
                if self._idle_pools:
                    self._start_release_timer()


def _free_pools(pools_by_device: dict) -> None:
    for device, pools in pools_by_device.items():
        # ~MemPool frees the segments; run it on the pool's device, not the
        # calling thread's.
        with torch.cuda.device(device):
            pools.clear()


# Arbitrary, as for the diffusion worker's idle allocator-cache release.
_fast_processor_cuda_pools = _FastProcessorCudaPools(idle_release_s=1.0)

# Trim unused PyTorch caching-allocator segments in the tokenizer process only
# once all in-flight GPU multimodal requests have drained for this long, and
# only when reserved exceeds allocated by at least this threshold.
_TOKENIZER_IDLE_CACHE_TRIM_DELAY_S = 5.0
_TOKENIZER_IDLE_CACHE_TRIM_THRESHOLD_BYTES = 128 << 20


_active_gpu_mm_slot: contextvars.ContextVar[Optional["_GpuMmSlotLease"]] = (
    contextvars.ContextVar("_active_gpu_mm_slot", default=None)
)


class _GpuMmSlotLease:
    """Reference-counted permit held by a request and its shielded background tasks."""

    def __init__(
        self,
        gate: "_TokenizerGpuRequestGate",
        sem: asyncio.Semaphore,
        loop: asyncio.AbstractEventLoop,
        *,
        enable_idle_trim: bool,
    ) -> None:
        self._gate = gate
        self._sem = sem
        self._loop = loop
        self._enable_idle_trim = enable_idle_trim
        self._lock = threading.Lock()
        self._refcount = 1

    def retain(self) -> bool:
        with self._lock:
            if self._refcount <= 0:
                return False
            self._refcount += 1
            return True

    def release(self) -> None:
        with self._lock:
            if self._refcount <= 0:
                return
            self._refcount -= 1
            if self._refcount > 0:
                return
        self._release_permit()

    def _release_permit(self) -> None:
        try:
            running = asyncio.get_running_loop()
        except RuntimeError:
            running = None
        if running is self._loop:
            self._sem.release()
        elif not self._loop.is_closed():
            self._loop.call_soon_threadsafe(self._sem.release)
        self._gate._on_exit(enable_idle_trim=self._enable_idle_trim)


def attach_task_to_active_gpu_mm_slot(task: asyncio.Task) -> None:
    """Keep the caller's GPU request slot occupied until a shielded task finishes."""
    lease = _active_gpu_mm_slot.get()
    if lease is None or task.done():
        return
    if lease.retain():
        task.add_done_callback(lambda _t: lease.release())


class _TokenizerGpuRequestGate:
    """Bound concurrent GPU-backed multimodal requests in a tokenizer process.

    Caps in-flight GPU image decodes (e.g. nvJPEG) and unwrapped GPU features so
    high HTTP concurrency (c64/c96+) cannot pile up dozens of decoded tensors on
    GPU 0 simultaneously, and trims idle caching-allocator slack once traffic
    drains without synchronizing on the hot path.
    """

    def __init__(
        self,
        *,
        slots: int,
        device_id: int,
        idle_trim_delay_s: float = _TOKENIZER_IDLE_CACHE_TRIM_DELAY_S,
        idle_trim_threshold_bytes: int = _TOKENIZER_IDLE_CACHE_TRIM_THRESHOLD_BYTES,
    ) -> None:
        self._slots = max(1, int(slots))
        self._device_id = int(device_id)
        self._idle_trim_delay_s = float(idle_trim_delay_s)
        self._idle_trim_threshold_bytes = int(idle_trim_threshold_bytes)
        self._semaphores: weakref.WeakKeyDictionary[
            asyncio.AbstractEventLoop, asyncio.Semaphore
        ] = weakref.WeakKeyDictionary()
        self._lock = threading.Lock()
        self._active = 0
        self._trim_timer: Optional[threading.Timer] = None
        self._closed = False

    @property
    def slots(self) -> int:
        return self._slots

    def _semaphore_for_running_loop(
        self,
    ) -> Tuple[asyncio.AbstractEventLoop, asyncio.Semaphore]:
        loop = asyncio.get_running_loop()
        sem = self._semaphores.get(loop)
        if sem is None:
            sem = asyncio.Semaphore(self._slots)
            self._semaphores[loop] = sem
        return loop, sem

    def _on_enter(self) -> None:
        with self._lock:
            self._active += 1
            if self._trim_timer is not None:
                self._trim_timer.cancel()
                self._trim_timer = None

    def _on_exit(self, *, enable_idle_trim: bool = True) -> None:
        with self._lock:
            self._active = max(0, self._active - 1)
            if (
                enable_idle_trim
                and self._active == 0
                and not self._closed
                and self._trim_timer is None
            ):
                self._start_trim_timer_locked()

    def _start_trim_timer_locked(self) -> None:
        if self._idle_trim_delay_s < 0:
            return
        timer = threading.Timer(self._idle_trim_delay_s, self._trim_if_idle)
        timer.daemon = True
        self._trim_timer = timer
        timer.start()

    def _trim_if_idle(self) -> None:
        with self._lock:
            self._trim_timer = None
            if self._active > 0 or self._closed:
                return
        try:
            if not torch.cuda.is_available() or not torch.cuda.is_initialized():
                return
            with torch.cuda.device(self._device_id):
                reserved = torch.cuda.memory_reserved(self._device_id)
                allocated = torch.cuda.memory_allocated(self._device_id)
                if reserved - allocated >= self._idle_trim_threshold_bytes:
                    torch.cuda.empty_cache()
        except Exception:
            logger.debug("Idle tokenizer CUDA cache trim skipped", exc_info=True)

    @asynccontextmanager
    async def slot(self, *, enable_idle_trim: bool = True) -> AsyncIterator[None]:
        loop, sem = self._semaphore_for_running_loop()
        await sem.acquire()
        self._on_enter()
        lease = _GpuMmSlotLease(self, sem, loop, enable_idle_trim=enable_idle_trim)
        token = _active_gpu_mm_slot.set(lease)
        try:
            yield
        finally:
            _active_gpu_mm_slot.reset(token)
            lease.release()

    def shutdown(self) -> None:
        with self._lock:
            self._closed = True
            if self._trim_timer is not None:
                self._trim_timer.cancel()
                self._trim_timer = None


def build_gpu_mm_request_gate(
    *,
    keep_mm_features_on_device: bool,
    worker_num: int,
    device_id: int,
) -> Optional[_TokenizerGpuRequestGate]:
    """Build a tokenizer GPU request gate when GPU feature transport is active.

    GPU transports (``cuda_ipc`` / ``cuda_vmm``) bypass ``_FastProcessorCudaPools``
    and keep full preprocessed feature tensors resident in the tokenizer's CUDA
    allocator until wrapped, so cap concurrent requests (16 base, scaling by 8
    per worker). CPU transport already isolates GPU temporaries in
    ``_FastProcessorCudaPools`` and budgets in-flight ``/dev/shm`` features, so
    keep its ungated fast path.
    """
    if not keep_mm_features_on_device:
        return None
    workers = max(1, int(worker_num))
    return _TokenizerGpuRequestGate(slots=max(16, workers * 8), device_id=device_id)


@asynccontextmanager
async def gpu_mm_request_slot(
    processor: Any, *, enable_idle_trim: bool = True
) -> AsyncIterator[None]:
    """Acquire a processor's GPU multimodal request slot when applicable."""
    slot_fn = getattr(processor, "gpu_mm_request_slot", None)
    if slot_fn is None:
        yield
        return
    async with slot_fn(enable_idle_trim=enable_idle_trim):
        yield


class MultimodalProcessorMixin:
    """Share media loading and preprocessing resources across training and serving."""

    gpu_image_decode = True  # Enable device image decoding by default
    # False keeps images in their stored orientation, ignoring the EXIF tag.
    apply_exif_orientation = True
    gpu_video_decode = True
    smart_rgb_conversion = False
    auto_mm_io_worker_num = 4
    # Processors opt out only when their preprocessing is not thread-safe. The
    # worker pool gives each thread its own `copy.deepcopy` of the HF processor
    # and injects it, and the single function it runs --
    # `process_and_combine_mm_data` -- resolves that clone instead of
    # `self._processor`, so isolation does not depend on the subclass.
    supports_mm_processor_concurrency = True
    require_saved_image_merge_size = True
    validate_saved_image_merge_size_at_init = True
    _spatial_merge_hf_config = None
    _spatial_merge_size = None
    _default_image_token_processor = None
    # Model dtype that image and video pixel values are cast to before transport.
    _pixel_values_dtype: Optional[torch.dtype] = None
    _tokenizer_auto_adds_specials: bool = False
    video_preprocessing_device = None
    precompute_hash_before_cpu_transfer = False
    keep_mm_features_on_device = False

    def _worker_thread_initializer(self):
        """Runs first on every IO and processor worker thread; None runs nothing."""
        return None

    def _worker_task_setup(self):
        """Runs before every IO and processor worker task not submitted inside
        `cpu_only_media_tasks()`; None runs nothing."""
        return None

    def _initialize_processor(self, hf_config, _processor, *, processor_config):
        self.hf_config = hf_config
        self._processor = _processor

        configure_worker_media_policy(processor_config)

        self.image_processor_backend = processor_config.image_processor_backend
        self.disable_fast_image_processor = self.image_processor_backend == "pil"

        mm_process_config = processor_config.mm_process_config
        self.mm_process_config = mm_process_config
        self.image_config = mm_process_config.get("image", {})
        self.video_config = mm_process_config.get("video", {})
        self.audio_config = mm_process_config.get("audio", {})
        self._spatial_merge_hf_config = self.hf_config
        self._spatial_merge_size = validate_image_merge_size(
            self._processor,
            self.image_config,
            get_vision_spatial_merge_size(self.hf_config),
            require_saved_merge_size=self.require_saved_image_merge_size,
            check_saved_merge_size=self.validate_saved_image_merge_size_at_init,
        )
        self._default_image_token_processor = (
            self._processor
            if uses_default_hf_image_token_counts(self._processor, self.image_config)
            else None
        )

        # name of the feature filed
        # TODO: pass from processors
        self.FEATURE_NAMES = [
            "pixel_values",
            "pixel_values_videos",
            "audio_features",
            "input_features",
        ]

        self._tokenizer = _tokenizer_of(self._processor)

        # Same guard as in serving_chat.py against double BOS.
        try:
            self._tokenizer_auto_adds_specials = len(self._tokenizer.encode("")) > 0
        except Exception:
            self._tokenizer_auto_adds_specials = False

        requested_mm_io_worker_num = processor_config.mm_io_worker_num
        if requested_mm_io_worker_num:
            self.mm_io_worker_num = requested_mm_io_worker_num
            io_worker_source = "explicit"
        else:
            self.mm_io_worker_num = self.auto_mm_io_worker_num
            io_worker_source = "auto"
        self.io_executor = MediaThreadPool(
            max_workers=self.mm_io_worker_num,
            thread_name_prefix="sglang-mm-io",
            initializer=self._worker_thread_initializer(),
            prepare_task=self._worker_task_setup(),
        )
        if self.mm_io_worker_num > 4:
            logger.info(
                "Multimodal data loading enabled with %d worker threads (%s).",
                self.mm_io_worker_num,
                io_worker_source,
            )
        # frame sampling and resizing for one video at a time, off the event loop: a
        # video already decodes on many decoders in parallel, and a second video
        # decoding at the same time slows both down
        self.video_preprocess_executor = MediaThreadPool(
            max_workers=1,
            thread_name_prefix="sglang-mm-video",
            initializer=self._worker_thread_initializer(),
            prepare_task=self._worker_task_setup(),
        )
        # 0 selects `_auto_mm_decode_slots`
        self.requested_mm_decode_slots = processor_config.mm_decode_slots
        requested_mm_processor_worker_num = processor_config.mm_processor_worker_num
        self.mm_processor_worker_num = (
            requested_mm_processor_worker_num
            or self._resolve_auto_mm_processor_worker_num()
        )
        if (
            self.mm_processor_worker_num > 1
            and not self.supports_mm_processor_concurrency
        ):
            logger.warning(
                "Concurrent multimodal processing is not supported by %s; "
                "using synchronous processing.",
                type(self).__name__,
            )
            self.mm_processor_worker_num = 1
        self.mm_processor_executor = None
        if self.mm_processor_worker_num > 1:
            try:
                # A callable, not the object: subclasses finish customizing
                # `_processor` after this returns, and the workers must clone it
                # as the subclass left it.
                self.mm_processor_executor = MultimodalProcessorExecutor(
                    lambda: self._processor,
                    self.mm_processor_worker_num,
                    initializer=self._worker_thread_initializer(),
                    prepare_task=self._worker_task_setup(),
                )
            except Exception:
                logger.warning(
                    "Unable to clone the multimodal processor for concurrent "
                    "workers; falling back to synchronous processing.",
                    exc_info=True,
                )
                self.mm_processor_worker_num = 1
        if self.mm_processor_executor is not None:
            logger.info(
                "Multimodal processor concurrency enabled with %d isolated "
                "worker threads (%s).",
                self.mm_processor_worker_num,
                "auto" if requested_mm_processor_worker_num == 0 else "explicit",
            )

    def shutdown(self) -> None:
        """Stop every processor-side executor."""
        self.io_executor.shutdown(wait=False, cancel_futures=True)
        self.video_preprocess_executor.shutdown(wait=False, cancel_futures=True)
        if self.mm_processor_executor is not None:
            self.mm_processor_executor.shutdown()

    def _resolve_auto_mm_processor_worker_num(self) -> int:
        """Worker count when none is requested; serving overrides this."""
        return 1

    def _init_media_decode_slots(self) -> None:
        """Bound the requests whose decoded media are held at once, decoding or
        waiting for the processor. A holder drops its decoded media before releasing.

        For processors that decode media off the event loop, once the processor
        workers and the feature transport are settled.
        """
        slots = self.requested_mm_decode_slots or self._auto_mm_decode_slots()
        logger.info(
            "Multimodal decode slots: %d (%s).",
            slots,
            "--mm-decode-slots" if self.requested_mm_decode_slots else "auto",
        )
        self.media_decode_slots = asyncio.Semaphore(slots)

    @asynccontextmanager
    async def _hold_decode_slot(self, base_output) -> AsyncIterator[None]:
        """Hold a decode slot while ``base_output``'s videos are decoded and processed.

        The videos are dropped before the slot is released, on cancellation too.
        """
        async with self.media_decode_slots:
            try:
                yield
            finally:
                base_output.videos = None

    def _auto_mm_decode_slots(self) -> int:
        # One per processor worker. While a worker's GPU temporaries sit in a
        # pool of their own, one more request can decode beside them.
        return self.mm_processor_worker_num + int(
            self._releases_fast_processor_cuda_pool(self._video_processor_device())
        )

    def _video_processor_device(self) -> Optional[str]:
        """The device a video request's processor call runs on; serving overrides this."""
        return None

    def _releases_fast_processor_cuda_pool(self, device: Optional[str]) -> bool:
        return (
            device is not None
            and torch.device(device).type == "cuda"
            and self._features_go_to_host
        )

    async def _run_mm_processor(self, function, **kwargs):
        # The function always gets a processor: a worker's clone, or the original inline.
        if self.mm_processor_executor is None:
            return function(processor=self._processor, **kwargs)
        return await self.mm_processor_executor.run(function, **kwargs)

    @property
    def _features_go_to_host(self) -> bool:
        """Whether preprocessed features move to the host as soon as they are made."""
        return (
            not self.keep_mm_features_on_device
            and not self.precompute_hash_before_cpu_transfer
        )

    @contextmanager
    def _temporary_fast_processor_cuda_pool(self, device: Optional[str]):
        """Keep fast-processor CUDA temporaries in a pool that is freed when idle."""
        if not self._releases_fast_processor_cuda_pool(device):
            yield
            return

        with _fast_processor_cuda_pools.use(torch.device(device)):
            yield

    def _cast_pixel_values(self, value):
        if (
            self._pixel_values_dtype is not None
            and isinstance(value, torch.Tensor)
            and value.dtype == torch.float32
        ):
            return value.to(self._pixel_values_dtype)
        return value

    def _move_processor_output_to_cpu(self, result):
        # Cast while still on the GPU so the host copy moves half the bytes.
        for key in ("pixel_values", "pixel_values_videos"):
            if key in result:
                result[key] = self._cast_pixel_values(result[key])

        if self.keep_mm_features_on_device:
            return

        for name, value in result.items():
            # Features are hashed on the GPU first;
            # _precompute_hashes_before_cpu_transfer copies them afterwards.
            if name in self.FEATURE_NAMES and not self._features_go_to_host:
                continue
            result[name] = move_feature_to_cpu(value)

    @classmethod
    def _load_single_item(
        cls,
        data,
        modality: Modality,
        frame_count_limit=None,
        audio_sample_rate: Optional[int] = None,
        discard_alpha_channel=True,
        video_decode_device: Optional[str] = None,
        gpu_image_decode: Optional[GPUImageDecodeMode] = None,
    ):
        """
        Load a single multimodal data.

        If data is processor_output or precomputed embedding, return directly.

        Class method that can be pickled for multiprocessing. ``gpu_image_decode``
        is the instance's resolved mode; None falls back to the class default.
        """
        if cls._is_preprocessed_input(data):
            return data
        if gpu_image_decode is None:
            gpu_image_decode = cls.gpu_image_decode
        try:
            if modality == Modality.IMAGE:
                img, _ = load_image(
                    data,
                    gpu_image_decode,
                    apply_exif_orientation=cls.apply_exif_orientation,
                )
                if isinstance(img, torch.Tensor):
                    return img  # JPEG already decoded to a device tensor
                # PIL decodes lazily; do it here in the io worker so the decode
                # doesn't run later on the event-loop thread.
                if discard_alpha_channel:
                    if cls.smart_rgb_conversion:
                        return smart_to_rgb(img)
                    if img.mode != "RGB":
                        return img.convert("RGB")
                img.load()
                return img
            elif modality == Modality.VIDEO:
                if video_decode_device is None:
                    video_decode_device = cls.video_preprocessing_device
                return load_video(
                    data, use_gpu=cls.gpu_video_decode and video_decode_device != "cpu"
                )
            elif modality == Modality.AUDIO:
                return load_audio(data, audio_sample_rate)

        except CLIENT_MEDIA_EXCEPTIONS as e:
            error, cause = media_load_error(ValueError, modality, data, e)
        except Exception as e:
            error, cause = media_load_error(RuntimeError, modality, data, e)
        else:
            return None
        raise error from cause

    @classmethod
    def _loads_on_cpu(cls, data, modality: Modality) -> bool:
        """Whether `_load_single_item` keeps this item off the GPU."""
        return modality == Modality.AUDIO or cls._is_preprocessed_input(data)

    @staticmethod
    def _chosen_load_kwargs(
        *,
        video_decode_device: Optional[str],
        gpu_image_decode: Optional[GPUImageDecodeMode],
    ) -> dict:
        # Legacy loader overrides predate these arguments, so only chosen ones are sent.
        load_kwargs = {}
        if video_decode_device is not None:
            load_kwargs["video_decode_device"] = video_decode_device
        if gpu_image_decode is not None:
            load_kwargs["gpu_image_decode"] = gpu_image_decode
        return load_kwargs

    @staticmethod
    def _get_preprocessed_input_format(data):
        """returns the detailed format if the provided data is already preprocessed.
        returns none if the provided data is not preprocessed
        """
        if not isinstance(data, dict):
            return None
        data_format = data.get("format")
        if isinstance(data_format, MultimodalInputFormat):
            return data_format
        if data_format in (
            MultimodalInputFormat.PROCESSOR_OUTPUT.name,
            "processor_output",
        ):
            return MultimodalInputFormat.PROCESSOR_OUTPUT
        if data_format in (
            MultimodalInputFormat.PRECOMPUTED_EMBEDDING.name,
            "precomputed_embedding",
        ):
            return MultimodalInputFormat.PRECOMPUTED_EMBEDDING
        return None

    @classmethod
    def _is_preprocessed_input(cls, data):
        """returns if the data is already preprocessed (by the vlm processor)"""
        return cls._get_preprocessed_input_format(data) is not None

    def _submit_mm_data_loading_tasks_simple(
        self,
        data_list: Optional[list],
        modality: Modality,
        audio_sample_rate: Optional[int],
        discard_alpha_channel: bool,
        video_decode_device: Optional[str] = None,
        gpu_image_decode: Optional[GPUImageDecodeMode] = None,
    ) -> List[Tuple[Modality, int, concurrent.futures.Future]]:
        """
        Simple version: For one modal data submit IO load task.
        Return:
            List[(modality, index_in_that_modality, future)]
        """
        futures: List[Tuple[Modality, int, concurrent.futures.Future]] = []

        if not data_list:
            logger.debug(
                "[_submit_mm_data_loading_tasks_simple] no data for modality=%s",
                modality.name,
            )
            return futures

        load_kwargs = self._chosen_load_kwargs(
            video_decode_device=video_decode_device, gpu_image_decode=gpu_image_decode
        )
        for idx, data in enumerate(data_list):
            logger.debug(
                "[_submit_mm_data_loading_tasks_simple] submit load task: "
                "modality=%s, index=%d, data_type=%s",
                modality.name,
                idx,
                type(data),
            )
            with cpu_only_media_tasks(self._loads_on_cpu(data, modality)):
                future = self.io_executor.submit(
                    self.__class__._load_single_item,
                    data,
                    modality,
                    None,  # frame_count_limit: no consider for fast path
                    audio_sample_rate,
                    discard_alpha_channel,
                    **load_kwargs,
                )
            futures.append((modality, idx, future))

        return futures

    @staticmethod
    def _validate_one_modality(modality: Modality, data_list: Optional[list]):
        if data_list is None:
            return
        if not isinstance(data_list, list):
            raise TypeError(
                f"{modality.name} must be a list or None, got {type(data_list)}"
            )

        formatted_indices = []
        for idx, item in enumerate(data_list):
            if MultimodalProcessorMixin._is_preprocessed_input(item):
                formatted_indices.append(idx)

        if formatted_indices:
            if len(data_list) != 1:
                raise ValueError(
                    f"For {modality}, when providing a 'processor_output' or "
                    f"'precomputed_embedding', you must pass exactly one item; "
                    f"received {len(data_list)} items (formatted at indices {formatted_indices})."
                )

    @staticmethod
    def validate_mm_data(
        image_data: Optional[list] = None,
        video_data: Optional[list] = None,
        audio_data: Optional[list] = None,
    ):
        """
        Validate multimodal input lists per modality.

        Rule per modality (image/video/audio):
        - Either the list has exactly one item and that single item is a dict with
          format in {"processor_output", "precomputed_embedding"};
        - Or, the list contains only "normal" items (i.e., does not include any
          item whose format is one of the two above).

        Empty or None lists are considered valid.
        """

        MultimodalProcessorMixin._validate_one_modality(Modality.IMAGE, image_data)
        MultimodalProcessorMixin._validate_one_modality(Modality.VIDEO, video_data)
        MultimodalProcessorMixin._validate_one_modality(Modality.AUDIO, audio_data)

    async def _load_media_lists(
        self,
        image_data: Optional[list],
        video_data: Optional[list],
        audio_data: Optional[list],
        *,
        audio_sample_rate: Optional[int],
        discard_alpha_channel: bool,
        video_decode_device: Optional[str] = None,
        gpu_image_decode: Optional[GPUImageDecodeMode] = None,
        prompt: Optional[concurrent.futures.Future] = None,
    ) -> Tuple[List[Any], List[Any], List[Any]]:
        futures: List[Tuple[Modality, int, concurrent.futures.Future]] = []

        modalities_data = [
            (image_data, Modality.IMAGE),
            (video_data, Modality.VIDEO),
            (audio_data, Modality.AUDIO),
        ]

        for data_list, modality in modalities_data:
            futures.extend(
                self._submit_mm_data_loading_tasks_simple(
                    data_list,
                    modality,
                    audio_sample_rate,
                    discard_alpha_channel,
                    video_decode_device=video_decode_device,
                    gpu_image_decode=gpu_image_decode,
                )
            )

        logger.debug("[load_mm_data(simple)] total futures submitted: %d", len(futures))

        images: List[Any] = [None] * len(image_data) if image_data else []
        videos: List[Any] = [None] * len(video_data) if video_data else []
        audios: List[Any] = [None] * len(audio_data) if audio_data else []

        try:
            await self._collect_loaded_media(futures, images, videos, audios, prompt)
        except BaseException:
            # No caller takes ownership on failure. Drop queued loads and
            # reclaim even decoders that finish after cancellation.
            for _, _, future in futures:
                future.cancel()
            # A second cancellation must not cancel the wrappers while the
            # underlying workers still own their decoders.
            pending = {
                asyncio.wrap_future(f)
                for modality, _, f in futures
                if modality == Modality.VIDEO and not f.done()
            }
            while pending:
                try:
                    done, pending = await asyncio.wait(pending)
                except asyncio.CancelledError:
                    # A disconnect can cancel every wait, even after completion.
                    done = {job for job in pending if job.done()}
                    pending -= done
                for job in done:
                    if not job.cancelled():
                        job.exception()
            for modality, _, future in futures:
                if (
                    modality == Modality.VIDEO
                    and not future.cancelled()
                    and future.exception() is None
                ):
                    _close_video_decoder(future.result())
            # The original error's traceback retains this frame.
            futures = future = pending = done = job = None
            raise
        return images, videos, audios

    @staticmethod
    async def _collect_loaded_media(futures, images, videos, audios, prompt=None):
        group = [future for _, _, future in futures]
        await _wait_for_media_loads(group, prompt)
        for modality, idx, future in futures:
            try:
                result = await worker_result(future, group)
            except ValueError as e:
                logger.info(
                    "[load_mm_data(simple)] invalid %s data at index=%d: %s",
                    modality.name,
                    idx,
                    e,
                )
                raise ValueError(
                    f"An exception occurred while loading {modality.name} data "
                    f"at index {idx}: {e}"
                ) from e
            except Exception as e:
                logger.exception(
                    "[load_mm_data(simple)] error loading %s data at index=%d",
                    modality.name,
                    idx,
                )
                raise RuntimeError(
                    f"An exception occurred while loading {modality.name} data at index {idx}: {e}"
                )

            if modality == Modality.IMAGE:
                images[idx] = result
            elif modality == Modality.VIDEO:
                videos[idx] = result
            elif modality == Modality.AUDIO:
                audios[idx] = result

        logger.debug(
            "[load_mm_data(simple)] loaded counts: images=%d, videos=%d, audios=%d",
            len(images),
            len(videos),
            len(audios),
        )
