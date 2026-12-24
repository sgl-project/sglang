import asyncio
import concurrent.futures
import ctypes
import hashlib
import itertools
import logging
import os
import threading
import time
import traceback
from abc import ABC, abstractmethod
from collections import OrderedDict
from dataclasses import dataclass, field
from http import HTTPStatus
from typing import (
    Any,
    Awaitable,
    Callable,
    Dict,
    Iterable,
    List,
    Optional,
    Set,
    Tuple,
)

import msgspec
import numpy as np
import torch
import zmq
import zmq.asyncio

from sglang.srt.configs.device_config import DeviceConfig
from sglang.srt.configs.load_config import LoadConfig
from sglang.srt.configs.model_config import ModelConfig
from sglang.srt.constants import is_health_check_request
from sglang.srt.disaggregation.encoder.preprocessor import (
    EncoderPreprocessor,
    EncoderPreprocessResult,
    _convert,
    _mm_grid_attrs,
)
from sglang.srt.disaggregation.encoder.receiver import (
    EmbeddingData,
    build_epd_mm_processor,
    is_epd_accelerator,
    video_meta_attrs_for,
)
from sglang.srt.disaggregation.encoder.wire import async_sock_recv
from sglang.srt.distributed.parallel_state import (
    create_custom_parallel_group,
    get_default_distributed_backend,
    get_mooncake_transfer_engine,
    init_distributed_environment,
    initialize_model_parallel,
)
from sglang.srt.environ import envs
from sglang.srt.layers.dp_attention import (
    init_dp_gathered_buffer,
    initialize_dp_attention_flags,
)
from sglang.srt.managers.io_struct import ProfileReq, ProfileReqType
from sglang.srt.managers.req_types import MultimodalDataItem
from sglang.srt.mem_cache.multimodal_cache import EmbeddingResult, MultiModalStaticCache
from sglang.srt.model_executor.model_runner_components.load_model_utils import (
    maybe_precompile_model_kernels_after_loading,
)
from sglang.srt.model_loader import get_model as load_model
from sglang.srt.multimodal.cache.digest import structured_digest
from sglang.srt.multimodal.cache.identity import build_processor_fingerprint
from sglang.srt.multimodal.encoder_preprocessing import (
    get_encoder_preprocessed_items,
    resolve_encoder_media_processor_config,
)
from sglang.srt.multimodal.media_io import configure_worker_media_policy
from sglang.srt.multimodal.modality import Modality
from sglang.srt.observability.metrics_collector import EncoderMetricsCollector
from sglang.srt.platforms import current_platform
from sglang.srt.runtime_context import (
    assert_published,
    get_device,
    get_disagg,
    get_exec,
    get_mm,
    get_model,
    get_parallel,
    get_serving,
    publish,
)
from sglang.srt.server_args import ServerArgs
from sglang.srt.utils.media_collectives import gather_errors
from sglang.srt.utils.media_wire import encode_media
from sglang.srt.utils.network import (
    NetworkAddress,
    config_socket,
    get_local_ip_auto,
    get_zmq_socket,
)

logger = logging.getLogger(__name__)


rid_lock = asyncio.Lock()
rid_to_receive_endpoint: Dict[str, Set[str]] = dict()
rid_to_receive_count: Dict[str, int] = dict()
cond_dict_lock = asyncio.Lock()
rid_to_cond: Dict[str, asyncio.Condition] = {}
encode_state_condition = asyncio.Condition()


async def _get_receive_condition(req_id: str) -> asyncio.Condition:
    async with cond_dict_lock:
        if req_id not in rid_to_cond:
            rid_to_cond[req_id] = asyncio.Condition()
        return rid_to_cond[req_id]


async def _notify_receive_waiters(req_id: str) -> None:
    """Wake an existing destination waiter without creating new state."""
    async with cond_dict_lock:
        cond = rid_to_cond.get(req_id)
    if cond is not None:
        async with cond:
            cond.notify_all()


ENCODER_MAX_BATCH_SIZE = envs.SGLANG_ENCODER_MAX_BATCH_SIZE.get()
ENCODER_MAX_BATCH_SIZE_EXPLICIT = envs.SGLANG_ENCODER_MAX_BATCH_SIZE.is_set()
# Watchdog: max time to wait for a batched /encode result. Bounds HTTP latency
# if the batch worker stalls (NCCL hang, dead worker proc, etc.).
ENCODER_REQ_TIMEOUT = envs.SGLANG_ENCODER_REQ_TIMEOUT.get()


async def await_task_completion_on_cancel(task: asyncio.Future, operation: str):
    """Keep resources live until the shielded operation reaches a safe point."""
    try:
        return await asyncio.shield(task)
    except asyncio.CancelledError:
        while not task.done():
            try:
                await asyncio.shield(task)
            except asyncio.CancelledError:
                continue
            except Exception:
                break
        if not task.cancelled() and task.exception() is not None:
            logger.error(
                "%s failed while draining cancellation",
                operation,
                exc_info=task.exception(),
            )
        raise


class EncoderMetaRegistry:
    """Per-part metadata shared by every encoder request lifecycle.

    Mooncake decoder ranks consume it early to allocate landing buffers. ZMQ
    publishes the same state for a uniform pipeline but does not consume it
    before encode/send completes.
    """

    def __init__(self, *, wait_timeout: float, sweep_timeout: float):
        # How long a decoder blocks in /scheduler_receive_meta_data.
        self.wait_timeout = wait_timeout
        # Backstop for state whose /send calls never all land.
        self.sweep_timeout = sweep_timeout
        self._rid_to_meta: Dict[str, dict] = {}
        self._rid_to_send_done: Dict[str, Set[str]] = {}
        self._pending_at: Dict[str, float] = {}
        self._sweeper_task: Optional[asyncio.Task] = None
        self._stale_release_tasks: Dict[str, asyncio.Task] = {}
        # Set only where the embedding also lives; None in the DP main process.
        self.on_release: Optional[Callable[[str], Awaitable[None]]] = None

    def _touch(self, req_id: str) -> None:
        self._pending_at[req_id] = time.monotonic()
        self._ensure_sweeper()

    def _ensure_sweeper(self) -> None:
        if self._sweeper_task is not None and not self._sweeper_task.done():
            return
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return
        self._sweeper_task = loop.create_task(self._sweep_loop())

    async def _sweep_loop(self) -> None:
        # Same idiom as DPDispatcher._cleanup_stale_mappings: one eternal
        # scanner; interval re-read each pass so the MMEncoder override applies.
        while True:
            await asyncio.sleep(max(self.sweep_timeout / 4, 0.01))
            now = time.monotonic()
            stale = [
                rid
                for rid, ts in self._pending_at.items()
                if now - ts > self.sweep_timeout
                and rid not in self._stale_release_tasks
            ]
            for rid in stale:
                self._schedule_stale_release(rid)

    def _schedule_stale_release(self, req_id: str) -> asyncio.Task:
        """Release one stale request without blocking cleanup of other requests."""
        if task := self._stale_release_tasks.get(req_id):
            return task
        task = asyncio.create_task(self._release_stale(req_id))
        self._stale_release_tasks[req_id] = task
        task.add_done_callback(
            lambda done, rid=req_id: self._finish_stale_release(rid, done)
        )
        return task

    def _finish_stale_release(self, req_id: str, task: asyncio.Task) -> None:
        if self._stale_release_tasks.get(req_id) is task:
            self._stale_release_tasks.pop(req_id)

    async def _release_stale(self, req_id: str) -> None:
        try:
            await self._release(req_id)
        except Exception:
            logger.exception("Failed to release stale encoder request %s", req_id)
            # Keep the request eligible for a later sweep without retrying in a
            # tight loop. Its metadata and buffer ownership remain intact.
            async with rid_lock:
                if req_id in self._pending_at:
                    self._pending_at[req_id] = time.monotonic()

    async def publish(
        self,
        req_id: str,
        nbytes: int,
        embedding_len: int,
        embedding_dim: int,
        error: Optional[str] = None,
    ) -> None:
        """Publish per-part metadata (or an error), wake waiters, arm the sweep."""
        meta = (
            {"error": error}
            if error is not None
            else {
                "embedding_size": nbytes,
                "embedding_len": embedding_len,
                "embedding_dim": embedding_dim,
            }
        )
        async with rid_lock:
            self._rid_to_meta[req_id] = meta
            self._touch(req_id)
        cond = await _get_receive_condition(req_id)
        async with cond:
            cond.notify_all()

    async def wait(self, req_id: str) -> Optional[dict]:
        """Block until req_id's metadata is published; TimeoutError past wait_timeout.
        No _touch here: a pull-first timestamp would let the sweeper pop the very
        Condition this waiter holds, stranding it when publish notifies a new one."""
        cond = await _get_receive_condition(req_id)
        async with cond:
            await asyncio.wait_for(
                cond.wait_for(lambda: self._rid_to_meta.get(req_id) is not None),
                timeout=self.wait_timeout,
            )
        return self._rid_to_meta.get(req_id)

    async def note_send_done(
        self, req_id: str, receive_count: int, destination_endpoint: str
    ) -> None:
        """Count one destination once; release after every receiver has sent."""
        async with rid_lock:
            completed = self._rid_to_send_done.setdefault(req_id, set())
            completed.add(destination_endpoint)
            all_done = len(completed) >= receive_count
        if all_done:
            await self._release(req_id)

    async def _release(self, req_id: str) -> None:
        if self.on_release is not None:
            await self.on_release(req_id)
        await self.discard(req_id)

    async def discard(self, req_id: str) -> None:
        """Drop the meta rendezvous state for req_id. Idempotent."""
        async with rid_lock:
            self._rid_to_meta.pop(req_id, None)
            self._rid_to_send_done.pop(req_id, None)
            self._pending_at.pop(req_id, None)
        async with cond_dict_lock:
            rid_to_cond.pop(req_id, None)


meta_registry = EncoderMetaRegistry(
    wait_timeout=ENCODER_REQ_TIMEOUT,
    sweep_timeout=envs.SGLANG_ENCODER_SEND_TIMEOUT.get(),
)


class MMError(Exception):
    def __init__(self, message, code=HTTPStatus.INTERNAL_SERVER_ERROR):
        self.message = message
        self.code = code
        super().__init__(self.message)


class BadRequestError(MMError):
    def __init__(self, message):
        super().__init__(message, code=HTTPStatus.BAD_REQUEST)


class InternalError(MMError):
    def __init__(self, message):
        super().__init__(message, code=HTTPStatus.INTERNAL_SERVER_ERROR)


class EncodeContext(msgspec.Struct):
    """One flattened encode batch; a single request is the N=1 case."""

    req_id: str  # first request's id, for cache prefetch keys and logs
    modality: Modality
    preprocess_result: EncoderPreprocessResult
    get_feature_fn: Any
    mm_feature: Any
    num_items: int
    items_per_req: List[int]  # grid entries per request, in flatten order
    aux_data: dict
    str_mm_hashes: Optional[List[str]]
    use_global_cache: bool
    is_health_check: bool


def _preprocess_layout_digest(ctx: EncodeContext) -> tuple[int, int]:
    """Hash metadata that must agree before TP ranks enter model forward."""

    def normalize(value):
        if isinstance(value, torch.Tensor):
            value = value.detach().cpu().numpy()
        if isinstance(value, np.ndarray):
            return (
                str(value.dtype),
                tuple(value.shape),
                tuple(value.reshape(-1).tolist()),
            )
        if isinstance(value, (list, tuple)):
            return tuple(normalize(item) for item in value)
        if isinstance(value, np.generic):
            return value.item()
        return value

    signature = (
        tuple(ctx.items_per_req),
        tuple(ctx.preprocess_result.token_counts),
        normalize(ctx.preprocess_result.grid_thw),
    )
    digest = hashlib.blake2b(encode_media(signature), digest_size=16).digest()
    return (
        int.from_bytes(digest[:8], byteorder="little", signed=True),
        int.from_bytes(digest[8:], byteorder="little", signed=True),
    )


@dataclass
class ReqState:
    """The result and in-flight work for one encoder request."""

    req_id: str
    embedding_data: Optional[EmbeddingData] = None
    active_encodes: int = 0
    active_sends: int = 0
    release_requested: bool = False
    preserve_metadata_on_release: bool = False
    embedding_ready: asyncio.Event = field(default_factory=asyncio.Event, repr=False)
    lifecycle_condition: asyncio.Condition = field(
        default_factory=asyncio.Condition, repr=False
    )


@dataclass(frozen=True)
class SendDestination:
    """One normalized destination for exactly one transfer."""

    endpoint: str
    session_id: Optional[str] = None
    buffer_address: Optional[int] = None

    @classmethod
    def from_host_port(
        cls,
        prefill_host: str,
        embedding_port: int,
        *,
        session_id: Optional[str] = None,
        buffer_address: Optional[int] = None,
    ) -> "SendDestination":
        return cls(
            endpoint=NetworkAddress(prefill_host, embedding_port).to_host_port_str(),
            session_id=session_id,
            buffer_address=buffer_address,
        )

    @classmethod
    def from_url(cls, url: str) -> "SendDestination":
        return cls(endpoint=NetworkAddress.parse(url).to_host_port_str())


class TensorWrapper:
    """Wrapper to keep tensor alive while exposing buffer for zero-copy."""

    def __init__(self, tensor):
        # Ensure tensor is on CPU and contiguous
        if is_epd_accelerator(tensor.device):
            tensor = tensor.cpu()
        if not tensor.is_contiguous():
            tensor = tensor.contiguous()

        # Keep tensor reference
        self.tensor = tensor
        self.shape = list(tensor.shape)
        self.dtype = tensor.dtype

    def __buffer__(self):
        data_ptr = self.tensor.data_ptr()
        total_bytes = self.tensor.numel() * self.tensor.element_size()
        c_obj = (ctypes.c_char * total_bytes).from_address(data_ptr)
        c_obj._keep_alive_ref = self
        return memoryview(c_obj)


class EncoderDelivery(ABC):
    """Transfer backend boundary. Send never releases the request."""

    def __init__(self, encoder: "MMEncoder"):
        self.encoder = encoder

    @abstractmethod
    async def send(
        self,
        state: ReqState,
        destination: SendDestination,
    ) -> None: ...

    @abstractmethod
    async def release(self, state: ReqState) -> None: ...


class MooncakeDelivery(EncoderDelivery):
    async def send(
        self,
        state: ReqState,
        destination: SendDestination,
    ) -> None:
        mm_data = await self.encoder._wait_for_embedding(state)
        await self.encoder._send(
            mm_data.embedding,
            mm_data,
            session_id=destination.session_id,
            buffer_address=destination.buffer_address,
            url=destination.endpoint,
        )

    async def release(self, state: ReqState) -> None:
        mm_data = state.embedding_data
        if mm_data is not None:
            self.encoder._deregister_shared_mr(mm_data)


class ZmqDelivery(EncoderDelivery):
    def __init__(self, encoder: "MMEncoder", *, cleanup_receive_state: bool) -> None:
        super().__init__(encoder)
        self.cleanup_receive_state = cleanup_receive_state

    async def send(
        self,
        state: ReqState,
        destination: SendDestination,
    ) -> None:
        mm_data = await self.encoder._wait_for_embedding(state)
        await self.encoder._send(mm_data.embedding, mm_data, url=destination.endpoint)

    async def release(self, state: ReqState) -> None:
        if not self.cleanup_receive_state:
            return
        async with rid_lock:
            rid_to_receive_endpoint.pop(state.req_id, None)
            rid_to_receive_count.pop(state.req_id, None)
        async with cond_dict_lock:
            rid_to_cond.pop(state.req_id, None)


_mm_feature_attrs = {
    Modality.IMAGE: ["pixel_values"],
    Modality.VIDEO: ["pixel_values_videos"],
    Modality.AUDIO: ["input_features"],
}


def _get_mm_feature(mm_inputs, modality):
    for attr in _mm_feature_attrs[modality]:
        if attr in mm_inputs:
            return mm_inputs[attr]
    raise ValueError(
        f"Feature attrs ({_mm_feature_attrs[modality]}) not found in {mm_inputs}"
    )


def _normalize_aux_value(val):
    """Keep numeric arrays as tensors and normalize object arrays to lists."""
    if val is None:
        return None
    if isinstance(val, np.ndarray):
        if val.dtype == object:
            return val.tolist()
        return torch.from_numpy(np.ascontiguousarray(val))
    if isinstance(val, np.generic):
        return val.item()
    if isinstance(val, (list, tuple)):
        return type(val)(_normalize_aux_value(v) for v in val)
    if isinstance(val, dict):
        return {k: _normalize_aux_value(v) for k, v in val.items()}
    return val


def _build_mm_aux_data(mm_inputs, model_type=None):
    # Video aux metadata, scoped to model_type's video-meta attrs.
    aux = {
        attr: _normalize_aux_value(mm_inputs.get(attr))
        for attr in video_meta_attrs_for(model_type)
    }
    if model_type in ("kimi_k3", "kimi_k31"):
        aux["original_image_sizes"] = _normalize_aux_value(
            mm_inputs.get("original_image_sizes")
        )
    return aux


# Per-image aux_data entries sliced per request when a batch is staged.
_PER_ITEM_AUX_KEYS = ("original_image_sizes", "item_hashes")


def _build_identity_processor(server_args: ServerArgs, model_config: ModelConfig):
    """The SGLang multimodal processor when it can identify images from their
    headers (epd_image_identity); None otherwise."""
    from sglang.srt.managers.multimodal_processor import (
        get_mm_processor_cls,
        import_processors,
    )
    from sglang.srt.multimodal.processors.base_processor import BaseMultimodalProcessor

    import_processors("sglang.srt.multimodal.processors")
    cls = get_mm_processor_cls(model_config.hf_config, model_config)
    if (
        cls is None
        or getattr(cls, "epd_image_identity", None)
        is BaseMultimodalProcessor.epd_image_identity
    ):
        return None
    return build_epd_mm_processor(
        server_args,
        model_config.hf_config,
        tokenizer_path=get_serving().tokenizer_path or get_model().model_path,
        model_config=model_config,
    )


class MMEncoder:
    # Class defaults keep encoders built without __init__ (unit tests) on the
    # generic path.
    identity_processor = None
    _mm_cache_namespace = "default"
    # Request-count admission (see admit_request); None = unbounded.
    _inflight_sem: Optional[asyncio.Semaphore] = None
    _admitted: Optional[Set[str]] = None
    use_pull_cache: bool = False

    def __init__(
        self,
        server_args: ServerArgs,
        schedule_path=None,
        dist_init_method=None,
        rank: int = 0,
        gpu_id: Optional[int] = None,
    ):
        """``gpu_id`` pins this encoder to a device other than
        ``base_gpu_id + rank`` — the DP launcher's per-worker placement. It is
        this instance's value, not a config change, so it travels as an
        argument."""
        assert_published(server_args, role="encoder")
        logger.info(f"init MMEncoder {rank}/{get_parallel().tp_size}")
        self.server_args = server_args
        configure_worker_media_policy(get_mm())
        self.transfer_backend = get_disagg().encoder_transfer_backend
        self.use_mooncake = self.transfer_backend == "mooncake"
        self.tp_size = get_parallel().tp_size
        self.rank = rank
        self._model_forward_lock = threading.Lock()
        self._active_cache_only_reqs = 0
        self._active_vit_forwards = 0
        # DP rank for metric labels; overridden by runtime.run_dp_worker.
        # 0 in the single-instance (non-DP) path.
        self.dp_rank = 0
        self.profiler = EncoderProfiler(rank)
        self._profiler_executor: Optional[concurrent.futures.ThreadPoolExecutor] = None

        self.model_config = ModelConfig.from_server_args(
            server_args,
        )
        self.load_config = LoadConfig(
            load_format=get_model().load_format,
            download_dir=get_model().download_dir,
            model_loader_extra_config=get_model().model_loader_extra_config,
            remote_instance_weight_loader_seed_instance_ip=get_model().remote_instance_weight_loader_seed_instance_ip,
            remote_instance_weight_loader_seed_instance_service_port=get_model().remote_instance_weight_loader_seed_instance_service_port,
            remote_instance_weight_loader_send_weights_group_ports=get_model().remote_instance_weight_loader_send_weights_group_ports,
        )
        self.model_type = getattr(
            self.model_config.hf_config, "model_type", "unknown"
        ).lower()

        self.device = get_device().device
        self.gpu_id = get_device().base_gpu_id + rank if gpu_id is None else gpu_id

        self.device_config = DeviceConfig(
            device=self.device,
            gpu_id=self.gpu_id,
        )

        torch.get_device_module(self.device).set_device(self.gpu_id)

        init_distributed_environment(
            backend=get_default_distributed_backend(self.device),
            world_size=get_parallel().tp_size,
            rank=rank,
            distributed_init_method=dist_init_method,
            local_rank=rank,
        )
        # The encoder uses a separate WORLD with tensor and attention-CP parallelism.
        parallel = get_parallel()
        attn_cp_size = parallel.attn_cp_size
        attn_tp_size = parallel.tp_size // attn_cp_size
        attn_cp_rank, attn_tp_rank = divmod(rank, attn_tp_size)
        parallel.override_permanently(
            tp_rank=rank,
            pp_size=1,
            pp_rank=0,
            attn_dp_size=1,
            attn_dp_rank=0,
            attn_tp_size=attn_tp_size,
            attn_tp_rank=attn_tp_rank,
            attn_cp_rank=attn_cp_rank,
            attn_dcp_size=1,
            moe_ep_size=1,
            moe_ep_rank=0,
            moe_dp_size=1,
            moe_tp_size=parallel.tp_size,
        )
        initialize_model_parallel()
        initialize_dp_attention_flags(server_args)
        init_dp_gathered_buffer(self.model_config)

        self.model = load_model(
            model_config=self.model_config,
            load_config=self.load_config,
            device_config=self.device_config,
        )
        encoder_media_processor_config = resolve_encoder_media_processor_config(
            self.model
        )
        maybe_precompile_model_kernels_after_loading(self.model, self.device)

        # CPU preprocessing pipeline (Rust-replaceable)
        self.preprocessor = EncoderPreprocessor(
            server_args=server_args,
            model_config=self.model_config,
            model_preprocessor=getattr(self.model, "preprocess_mm_for_encoder", None),
            encoder_media_processor_config=encoder_media_processor_config,
        )
        self.cache_namespace = build_processor_fingerprint(
            self.preprocessor,
            self.model_config.hf_config,
            extra={"encoder_model_path": self.model_config.model_path},
        )

        # Header-first image identity (see batch_encode). Single-GPU mooncake
        # encoders only: the path issues no TP collectives.
        self._identity_processor_checked = True
        if self.use_mooncake and get_parallel().tp_size == 1:
            self.identity_processor = _build_identity_processor(
                server_args, self.model_config
            )
            if self.identity_processor is not None:
                logger.info(
                    "Identity-first image encode enabled "
                    f"({type(self.identity_processor).__name__})"
                )
        # Embedding-cache keys carry the model and weight version, see
        # _mm_cache_key().
        self._mm_cache_model_id = f"{get_model().model_path}@{get_model().revision}"
        self.update_weight_version(get_serving().weight_version)

        self.context = zmq.asyncio.Context(2)
        self.sync_context = zmq.Context()  # Reuse sync context for thread pool
        self.scheduler_send_sockets = {}
        self.scheduler_send_locks = {}
        self.executor = concurrent.futures.ThreadPoolExecutor(max_workers=10)
        if self.use_mooncake and get_parallel().tp_size == 1:
            self._init_cache_only_pipeline()

        embedding_cache_size = int(os.environ.get("SGLANG_VLM_CACHE_SIZE_MB", "4096"))
        self.mm_cache = MultiModalStaticCache(embedding_cache_size * 1024 * 1024)
        self.mm_cache_lock = asyncio.Lock()

        self.send_timeout = envs.SGLANG_ENCODER_SEND_TIMEOUT.get()

        if schedule_path is not None:
            self.schedule_socket = get_zmq_socket(
                self.context, zmq.PULL, schedule_path, True
            )
        self.background_tasks: Set[asyncio.Task] = set()

        # Embedding dtype = model param dtype. Always available (both transfer
        # backends and the global-cache pool rely on it).
        self._embedding_dtype = next(self.model.parameters()).dtype
        self._element_size = torch.tensor(
            [], dtype=self._embedding_dtype
        ).element_size()
        self._embedding_dims = self._infer_embedding_dims()

        self._init_global_cache()

        if self.rank == 0:
            logger.info(
                f"Using transfer backend: {get_disagg().encoder_transfer_backend}"
            )

            if get_disagg().encoder_transfer_backend == "mooncake":
                self.local_ip = get_local_ip_auto()
                self.engine = None
                if not self.use_pull_cache:
                    self._ensure_mooncake_engine()

            self.req_states: Dict[str, ReqState] = {}
            # A DP caller can disappear before its encode creates ReqState.
            # Preserve that release intent until _acquire_encode_ref runs.
            self.abandoned_req_ids: Set[str] = set()
            # Need to ensure the NCCL launch order on rank0 matches the dispatch order rank>0
            self.encode_dispatch_lock = asyncio.Lock()

            if get_disagg().encoder_transfer_backend == "mooncake":
                self.delivery = MooncakeDelivery(self)
                # Embeddings live here, so registry cleanup uses the common release.
                meta_registry.on_release = self.release_request
                meta_registry.sweep_timeout = self.send_timeout
            else:
                self.delivery = ZmqDelivery(
                    self,
                    cleanup_receive_state=(
                        get_disagg().encoder_transfer_backend == "zmq_to_scheduler"
                    ),
                )

        logger.info(f"rank {rank} init finish ")

    def _init_global_cache(self) -> None:
        self.mm_global_cache_enabled = get_mm().enable_mm_global_cache
        self.embedding_store = None
        self.staging_ring = None
        self.mm_global_cache = None
        self.global_cache_tp_group = None
        tp_size = getattr(self, "tp_size", None)
        if tp_size is None:
            srv_args = getattr(self, "server_args", None)
            tp_size = (
                getattr(srv_args, "tp_size", None) if srv_args is not None else None
            )
        if tp_size is None:
            tp_size = get_parallel().tp_size
        if (
            self.use_mooncake
            and not self.mm_global_cache_enabled
            and envs.SGLANG_EPD_PULL_CACHE.get()
        ):
            logger.warning(
                "--encoder-only --encoder-transfer-backend mooncake with "
                "SGLANG_EPD_PULL_CACHE=1 expects --enable-mm-global-cache for "
                "stateless cache_only requests; cache_only /encode calls will "
                "fail without a backing global cache store."
            )
        self.use_pull_cache = bool(
            self.use_mooncake
            and tp_size == 1
            and envs.SGLANG_EPD_PULL_CACHE.get()
            and (
                self.identity_processor is not None
                or not getattr(self, "_identity_processor_checked", False)
            )
            and self.mm_global_cache_enabled
        )
        if not self.mm_global_cache_enabled:
            return

        if tp_size > 1:
            parallel = get_parallel()
            # Every rank participates in cache hit/fallback decisions, even
            # though only rank 0 needs the embedding data and host pools.
            group_ranks = torch.distributed.get_process_group_ranks(
                parallel.tp_group.cpu_group
            )
            self.global_cache_tp_group = create_custom_parallel_group(
                group_ranks=group_ranks, backend="gloo"
            )

        if self.rank != 0:
            return

        from sglang.srt.mem_cache.embedding_store import EmbeddingStoreFactory

        backend_name = get_mm().mm_global_cache_backend
        backend_kwargs: Dict[str, Any] = {}
        if backend_name == "mooncake" and not (
            envs.MOONCAKE_DEVICE.is_set() and envs.MOONCAKE_DEVICE.get()
        ):
            ib_cfg = get_disagg().disaggregation_ib_device
            if ib_cfg:
                from sglang.srt.distributed.device_communicators.mooncake_transfer_engine import (
                    get_ib_devices_for_gpu,
                )

                try:
                    resolved_ib = get_ib_devices_for_gpu(
                        str(ib_cfg).strip(), getattr(self, "gpu_id", 0)
                    )
                except ValueError:
                    resolved_ib = ""
                if resolved_ib:
                    backend_kwargs["device_name"] = resolved_ib

        embedding_store = EmbeddingStoreFactory.create_backend(
            backend_name, **backend_kwargs
        )
        self.embedding_store = embedding_store
        if self.use_mooncake and tp_size == 1 and self.use_pull_cache:
            from sglang.srt.disaggregation.encoder.gpu_staging_ring import (
                EncoderGpuStagingRing,
            )

            # Allocate the fixed pre-registered staging ring first so mount_gpu_segment()
            # sizes its 85% free-HBM Mooncake segment from remaining available VRAM.
            self.staging_ring = EncoderGpuStagingRing(
                embedding_store=embedding_store,
                dtype=self._embedding_dtype,
                device=self.device,
            )
            if hasattr(embedding_store, "mount_gpu_segment"):
                embedding_store.mount_gpu_segment(device=self.device)
        else:
            from sglang.srt.mem_cache.embedding_cache_controller import (
                EmbeddingCacheController,
            )

            self.mm_global_cache = EmbeddingCacheController(
                embedding_store=embedding_store,
                hidden_dims=self._embedding_dims,
                all_rank_get=False,
                dtype=self._embedding_dtype,
            )

    def _background_task_done(self, task: asyncio.Task) -> None:
        self.background_tasks.discard(task)
        try:
            task.result()
        except asyncio.CancelledError:
            pass
        except Exception:
            logger.exception("MMEncoder background task failed")

    def _create_background_task(self, awaitable: Awaitable[Any]) -> asyncio.Task:
        task = asyncio.create_task(awaitable)
        self.background_tasks.add(task)
        task.add_done_callback(self._background_task_done)
        return task

    def supports_modality(self, modality: Modality) -> bool:
        return self.preprocessor.supports_modality(modality)

    def _ensure_mooncake_engine(self):
        engine = getattr(self, "engine", None)
        if engine is not None:
            return engine
        engine = get_mooncake_transfer_engine()
        if engine is None:
            from sglang.srt.distributed.device_communicators.mooncake_transfer_engine import (
                init_mooncake_transfer_engine,
            )

            local_ip = getattr(self, "local_ip", None) or get_local_ip_auto()
            self.local_ip = local_ip
            engine = init_mooncake_transfer_engine(
                hostname=local_ip,
                gpu_id=self.gpu_id,
                ib_device=(
                    get_disagg().disaggregation_ib_device
                    or get_exec().moe.mooncake_ib_device
                ),
            )
        self.engine = engine
        return engine

    def enable_admission(self, max_inflight: int) -> None:
        """Bound the requests this encoder holds, from /encode until their
        result is released (all /send done, or the send sweep), mirroring the
        DP worker's SGLANG_ENCODER_DP_WORKER_MAX_INFLIGHT."""
        self._inflight_sem = asyncio.Semaphore(max(1, int(max_inflight)))
        self._admitted = set()

    async def admit_request(self, req_id: str, timeout: float) -> None:
        """Wait for an admission slot; raises MMError(503) on timeout."""
        if self._inflight_sem is None or req_id in self._admitted:
            return
        try:
            await asyncio.wait_for(self._inflight_sem.acquire(), timeout=timeout)
        except asyncio.TimeoutError:
            raise MMError(
                f"encoder busy: no admission slot within {timeout:.0f}s",
                code=HTTPStatus.SERVICE_UNAVAILABLE,
            )
        self._admitted.add(req_id)

    def _release_admission(self, req_id: str) -> None:
        if self._admitted is not None and req_id in self._admitted:
            self._admitted.discard(req_id)
            self._inflight_sem.release()

    def _mm_cache_key(self, item_hash) -> str:
        """Embedding-cache key of an image identity hash.

        The embedding also depends on the vision weights, so the key carries a
        model and weight-version namespace: after a weight update no stale
        embedding is served and old entries age out of the LRU caches.
        """
        return f"{self._mm_cache_namespace}:{item_hash}"

    def update_weight_version(self, weight_version) -> None:
        self.weight_version = str(weight_version)
        self._mm_cache_namespace = hashlib.sha1(
            f"{self._mm_cache_model_id}|{self.weight_version}".encode()
        ).hexdigest()[:16]
        logger.info(
            f"Embedding cache namespace {self._mm_cache_namespace} "
            f"(weight_version={self.weight_version})"
        )

    def _resolve_embedding_store(self) -> Any:
        store = getattr(self, "embedding_store", None)
        if store is not None:
            return store
        ring = getattr(self, "staging_ring", None)
        if ring is not None and getattr(ring, "embedding_store", None) is not None:
            return ring.embedding_store
        cache = getattr(self, "mm_global_cache", None)
        if cache is not None:
            return getattr(cache, "embedding_store", None)
        return None

    def export_mooncake_store_config(self) -> Optional[dict]:
        store = self._resolve_embedding_store()
        if store is not None and hasattr(store, "export_client_config"):
            return store.export_client_config()
        return None

    _MODEL_FORWARD_LOCK_GUARD = threading.Lock()

    def _get_model_forward_lock(self) -> threading.Lock:
        lock = getattr(self, "_model_forward_lock", None)
        if lock is None:
            with self._MODEL_FORWARD_LOCK_GUARD:
                lock = getattr(self, "_model_forward_lock", None)
                if lock is None:
                    lock = threading.Lock()
                    self._model_forward_lock = lock
        return lock

    def has_pending_embeddings(self) -> bool:
        if getattr(self, "req_states", None):
            return True
        if getattr(self, "_active_cache_only_reqs", 0) > 0:
            return True
        if getattr(self, "_active_vit_forwards", 0) > 0:
            return True
        if getattr(self, "_inflight_miss_futs", None):
            return True
        vit_q = getattr(self, "_vit_miss_queue", None)
        if vit_q is not None and not vit_q.empty():
            return True
        if getattr(self, "_peeked_vit_item", None) is not None:
            return True
        if getattr(self, "_l2_put_tasks", None):
            return True
        return False

    def close(self) -> None:
        """Release RDMA-registered caches, background tasks, and thread pools on shutdown."""
        if getattr(self, "_closed", False):
            return
        self._closed = True
        vit_task = getattr(self, "_vit_worker_task", None)
        if vit_task is not None and not vit_task.done():
            vit_task.cancel()
        for task in list(getattr(self, "_l2_put_tasks", ())):
            if not task.done():
                task.cancel()
        for task in list(getattr(self, "background_tasks", ())):
            if not task.done():
                task.cancel()
        for pool_attr in (
            "_vit_gpu_executor",
            "_l2_put_executor",
            "_l2_lookup_executor",
            "_profiler_executor",
        ):
            pool = getattr(self, pool_attr, None)
            if pool is not None:
                pool.shutdown(wait=False, cancel_futures=True)
        # Strict anti-UAF RDMA teardown order (no duplicate unmount):
        # 1) Unmount GPU HBM segment while backing tensor stays alive
        # 2) Drain staging ring PUTs & unregister ring MR
        # 3) Close EmbeddingCacheController if present
        # 4) Close embedding_store (which then frees HBM backing tensor)
        store = getattr(self, "embedding_store", None)
        ring = getattr(self, "staging_ring", None)
        cache = getattr(self, "mm_global_cache", None)
        if store is None and ring is not None:
            store = getattr(ring, "embedding_store", None)
        if store is not None and hasattr(store, "unmount_gpu_segment"):
            try:
                store.unmount_gpu_segment(release_tensor=False)
            except Exception:
                logger.warning(
                    "Failed to unmount encoder GPU HBM segment during close()",
                    exc_info=True,
                )
        if ring is not None and hasattr(ring, "close"):
            try:
                ring.close()
            except Exception:
                logger.warning(
                    "Failed to close encoder staging_ring during close()", exc_info=True
                )
        self.staging_ring = None
        if cache is not None and hasattr(cache, "close"):
            try:
                cache.close()
            except Exception:
                logger.warning("Failed to close encoder mm_global_cache", exc_info=True)
        self.mm_global_cache = None
        if store is not None and hasattr(store, "close"):
            try:
                store.close()
            except Exception:
                logger.warning(
                    "Failed to close encoder embedding_store during close()",
                    exc_info=True,
                )
        self.embedding_store = None
        mm_cache = getattr(self, "mm_cache", None)
        if mm_cache is not None and hasattr(mm_cache, "clear"):
            mm_cache.clear()
        executor = getattr(self, "executor", None)
        if executor is not None:
            executor.shutdown(wait=False, cancel_futures=True)
        for sock in list(getattr(self, "scheduler_send_sockets", {}).values()):
            try:
                sock.close(linger=0)
            except Exception:
                pass
        sched_sock = getattr(self, "schedule_socket", None)
        if sched_sock is not None:
            try:
                sched_sock.close(linger=0)
            except Exception:
                pass

    def _require_active_encode_state(self, req_id: str) -> ReqState:
        """Return the state holding an encode ref; never resurrect a request."""
        state = self.req_states.get(req_id)
        if state is None:
            raise InternalError(
                f"No request state exists while encoding request: {req_id}"
            )
        if state.active_encodes <= 0:
            raise InternalError(f"Request state has no active encode work: {req_id}")
        return state

    def _acquire_encode_ref(self, req_id: str) -> Optional[ReqState]:
        """Acquire a rank 0 encode ref before preprocessing can suspend."""
        if self.rank != 0:
            return None
        state = self.req_states.get(req_id)
        if state is None:
            state = ReqState(req_id)
            self.req_states[req_id] = state
        state.active_encodes += 1
        if req_id in self.abandoned_req_ids:
            state.release_requested = True
            self.abandoned_req_ids.discard(req_id)
        return state

    async def abandon_request(self, req_id: str) -> None:
        """Release now, or remember the release until encode state exists."""
        self.abandoned_req_ids.add(req_id)
        if req_id in self.req_states:
            self.abandoned_req_ids.discard(req_id)
            await self.release_request(req_id)

    def clear_abandoned_request(self, req_id: str) -> None:
        """Drop an unused release marker after the worker task exits."""
        self.abandoned_req_ids.discard(req_id)

    async def _release_encode_ref(self, state: Optional[ReqState]) -> None:
        if state is None:
            return
        async with state.lifecycle_condition:
            state.active_encodes -= 1
            assert state.active_encodes >= 0
            should_release = state.release_requested and state.active_encodes == 0
            state.lifecycle_condition.notify_all()
        if should_release:
            await self.release_request(state.req_id)

    def _embedding_state_for_stage(self, mm_data: EmbeddingData) -> ReqState:
        state = self._require_active_encode_state(mm_data.req_id)
        metadata = state.embedding_data
        if (
            metadata is not None
            and metadata.embedding is None
            and mm_data.embedding is not None
            and (metadata.shape != mm_data.shape or metadata.dtype != mm_data.dtype)
        ):
            raise InternalError(
                f"Embedding metadata mismatch for {mm_data.req_id}: "
                f"expected={metadata.shape}/{metadata.dtype}, "
                f"actual={mm_data.shape}/{mm_data.dtype}"
            )
        return state

    def _stage_embedding(self, mm_data: EmbeddingData) -> None:
        state = self._embedding_state_for_stage(mm_data)
        state.embedding_data = mm_data
        state.embedding_ready.set()

    def _stage_embedding_batch(self, embeddings: List[EmbeddingData]) -> None:
        """Validate the whole fused batch before publishing any result."""
        states = [self._embedding_state_for_stage(mm_data) for mm_data in embeddings]
        for state, mm_data in zip(states, embeddings):
            state.embedding_data = mm_data
        for state in states:
            state.embedding_ready.set()

    async def _wait_for_embedding(self, state: ReqState) -> EmbeddingData:
        await state.embedding_ready.wait()
        if state.embedding_data is None:
            raise InternalError(f"No embedding available for request: {state.req_id}")
        return state.embedding_data

    async def send_to_destination(
        self, state: ReqState, destination: SendDestination
    ) -> None:
        async with state.lifecycle_condition:
            if (
                self.req_states.get(state.req_id) is not state
                or state.release_requested
            ):
                raise InternalError(f"Encoder request was released: {state.req_id}")
            state.active_sends += 1
        try:
            await self.delivery.send(state, destination)
        finally:
            async with state.lifecycle_condition:
                state.active_sends -= 1
                state.lifecycle_condition.notify_all()

    async def release_request(
        self, req_id: str, *, preserve_metadata: bool = False
    ) -> None:
        """Release backend resources, then the embedding, through one path."""
        state = self.req_states.get(req_id)
        if state is None:
            self._release_admission(req_id)
            if not preserve_metadata:
                await meta_registry.discard(req_id)
            return
        async with state.lifecycle_condition:
            state.release_requested = True
            state.preserve_metadata_on_release |= preserve_metadata
            encode_is_active = state.active_encodes > 0

        # ``send_with_url`` may be waiting for a destination that will never
        # arrive after its HTTP caller disappears. Wake it so the worker slot
        # is retired together with the staged embedding.
        await _notify_receive_waiters(req_id)
        if encode_is_active:
            return

        async with state.lifecycle_condition:
            await state.lifecycle_condition.wait_for(lambda: state.active_sends == 0)
            if self.req_states.get(req_id) is not state:
                return
            self.req_states.pop(req_id, None)
        self._release_admission(req_id)
        if self.delivery is not None:
            await self.delivery.release(state)
        state.embedding_data = None
        if not state.preserve_metadata_on_release:
            await meta_registry.discard(req_id)

    async def register_embedding_destinations(
        self,
        req_id: str,
        expected_destination_count: int,
        destination_urls: Iterable[str],
    ) -> None:
        state = self.req_states.get(req_id)
        if state is None:
            # registration can beat /encode or its queued batch; only encode creates state
            try:
                async with encode_state_condition:
                    await asyncio.wait_for(
                        encode_state_condition.wait_for(
                            lambda: req_id in self.req_states
                        ),
                        timeout=ENCODER_REQ_TIMEOUT,
                    )
            except asyncio.TimeoutError as exc:
                raise MMError(
                    f"Timed out waiting for encoder request to start: {req_id}",
                    code=HTTPStatus.GATEWAY_TIMEOUT,
                ) from exc
            state = self.req_states.get(req_id)
        if state is None:
            raise BadRequestError(f"Encoder request is not active: {req_id}")

        async with state.lifecycle_condition:
            if self.req_states.get(req_id) is not state or state.release_requested:
                raise BadRequestError(f"Encoder request is not active: {req_id}")
            async with rid_lock:
                if req_id not in rid_to_receive_endpoint:
                    rid_to_receive_endpoint[req_id] = set()
                    rid_to_receive_count[req_id] = expected_destination_count
                registered_count = rid_to_receive_count[req_id]
                if registered_count != expected_destination_count:
                    raise BadRequestError(
                        f"Inconsistent receive_count for req_id={req_id}: "
                        f"registered {registered_count}, got {expected_destination_count}"
                    )
                rid_to_receive_endpoint[req_id].update(destination_urls)
            cond = await _get_receive_condition(req_id)
            async with cond:
                cond.notify_all()

    def _infer_embedding_dims(self) -> dict:
        """Infer per-modality embedding dimensions from hf_config at init time."""
        default = self.model_config.hidden_size
        hf_cfg = self.model_config.hf_config
        thinker_cfg = getattr(hf_cfg, "thinker_config", None)
        dims = {
            Modality.IMAGE: default,
            Modality.VIDEO: default,
            Modality.AUDIO: default,
        }

        vision_cfg = getattr(thinker_cfg, "vision_config", None) or getattr(
            hf_cfg, "vision_config", None
        )
        if vision_cfg is not None:
            out_hs = getattr(vision_cfg, "out_hidden_size", None)
            if out_hs is not None:
                ds = getattr(vision_cfg, "deepstack_visual_indexes", None)
                vis_dim = (
                    out_hs * (1 + len(ds))
                    if isinstance(ds, (list, tuple)) and ds
                    else out_hs
                )
                dims[Modality.IMAGE] = vis_dim
                dims[Modality.VIDEO] = vis_dim

        audio_cfg = getattr(thinker_cfg, "audio_config", None) or getattr(
            hf_cfg, "audio_config", None
        )
        if audio_cfg is not None:
            for attr in ("output_dim", "d_model"):
                val = getattr(audio_cfg, attr, None)
                if val and int(val) > 0:
                    dims[Modality.AUDIO] = int(val)
                    break

        logger.info(f"Global cache embedding dims: {dims}")
        return dims

    def slice_embedding(
        self,
        mm_embedding: torch.Tensor,
        token_counts: Iterable[int],
    ) -> List[torch.Tensor]:
        """Slice embeddings using preprocessing-owned token counts."""
        slices, offset = [], 0
        for count in token_counts:
            slices.append(mm_embedding[offset : offset + count])
            offset += count
        if mm_embedding.shape[0] != offset:
            raise InternalError(
                f"Encoder produced {mm_embedding.shape[0]} tokens, but "
                f"preprocessor metadata expected {offset}"
            )
        return slices

    def _calculate_hashes_from_features(
        self, mm_feature, preprocess_result: EncoderPreprocessResult, modality: Modality
    ) -> List[bytes]:
        """Identify each grid's exact model-facing features and metadata."""
        return [
            structured_digest(
                tuple(
                    item.cache_key
                    for item in self._build_model_mm_items(
                        mm_feature, preprocess_result, [index], modality
                    )
                )
            )
            for index in range(len(preprocess_result.grid_thw))
        ]

    def _encode_missing(
        self,
        mm_feature,
        preprocess_result: EncoderPreprocessResult,
        indices: List[int],
        modality: Modality = Modality.IMAGE,
        get_feature_fn=None,
    ) -> List[torch.Tensor]:
        """
        GPU Task: Run ViT inference ONLY on the subset of mm items missing from the cache.
        """
        token_counts = preprocess_result.token_counts
        mm_items = self._build_model_mm_items(
            mm_feature, preprocess_result, indices, modality
        )

        forward_start = time.perf_counter()
        with self._get_model_forward_lock(), torch.inference_mode():
            new_embeddings = get_feature_fn(mm_items)
            if new_embeddings.ndim != 2:
                new_embeddings = new_embeddings.reshape(-1, new_embeddings.shape[-1])
        if encoder_metrics_collector is not None:
            encoder_metrics_collector.observe_model_forward(
                time.perf_counter() - forward_start, modality=modality.name.lower()
            )

        return self.slice_embedding(new_embeddings, (token_counts[i] for i in indices))

    def _build_model_mm_items(
        self,
        mm_feature,
        preprocess_result: EncoderPreprocessResult,
        indices: List[int],
        modality: Modality,
    ) -> List[MultimodalDataItem]:
        """Build the model-facing items selected for one encoder forward.

        Model preprocessors can preserve an item-wise representation with
        ``EncoderPreprocessOutput``. This avoids concatenating and re-slicing
        features before encoder-DP knows which rank owns each item. Legacy
        processor outputs retain their aggregate tensor behavior.
        """
        mm_inputs = preprocess_result.mm_inputs
        grid_thw = preprocess_result.grid_thw
        preprocessed_items = get_encoder_preprocessed_items(mm_inputs)
        if preprocessed_items is not None:
            if len(preprocessed_items) != len(grid_thw):
                raise ValueError(
                    "Encoder preprocess item/grid mismatch: "
                    f"{len(preprocessed_items)} items != {len(grid_thw)} grids"
                )
            selected = [preprocessed_items[index] for index in indices]
            if any(item.modality != modality for item in selected):
                raise ValueError("Encoder preprocess output contains wrong modality")
            for item in selected:
                item.bind_processor_fingerprint(self.cache_namespace)
            return selected

        split_kimi_k3_images = (
            self.model_type == "kimi_k3" and modality == Modality.IMAGE
        )

        if modality == Modality.AUDIO:
            if isinstance(mm_feature, list):
                sub_feature = [mm_feature[i] for i in indices]
            else:
                sub_feature = mm_feature[list(indices)]
        else:
            feature_slices = []
            offsets = [0]
            curr = 0
            for grid in grid_thw:
                curr += self.preprocessor.get_num_patches(grid, modality)
                offsets.append(curr)
            for idx in indices:
                feature_slices.append(mm_feature[offsets[idx] : offsets[idx + 1]])
            if not split_kimi_k3_images:
                sub_feature = (
                    feature_slices[0]
                    if len(feature_slices) == 1
                    else torch.cat(feature_slices, dim=0)
                )

        if split_kimi_k3_images:
            mm_items = [
                MultimodalDataItem.from_dict(
                    {"modality": modality, "feature": _convert(feature)}
                )
                for feature in feature_slices
            ]
        else:
            mm_items = [
                MultimodalDataItem.from_dict(
                    {
                        "modality": modality,
                        "feature": (
                            sub_feature
                            if isinstance(sub_feature, list)
                            else _convert(sub_feature)
                        ),
                    }
                )
            ]

        for key, value in mm_inputs.items():
            if key in _mm_feature_attrs.get(modality, []):
                continue
            value = _convert(value)
            if key in _mm_grid_attrs.get(modality, []):
                if split_kimi_k3_images:
                    for mm_item, idx in zip(mm_items, indices):
                        mm_item.set(key, value[idx : idx + 1])
                else:
                    mm_items[0].set(key, value[indices])
            else:
                for mm_item in mm_items:
                    mm_item.set(key, value)
        for item in mm_items:
            item.bind_processor_fingerprint(self.cache_namespace)
        return mm_items

    async def _prepare_encode_context(
        self,
        requests: List[dict],
        modality: Modality,
        *,
        use_global_cache: bool,
        is_health_check: bool = False,
    ) -> EncodeContext:
        """Flatten a batch of requests into one EncodeContext (single = N of 1)."""
        modality_str = modality.name.lower()
        preprocess_start = time.perf_counter()
        try:
            (
                preprocess_result,
                items_per_req,
            ) = await self.preprocessor.process_batch_mm_items(requests, modality)
        except MMError:
            raise
        except NotImplementedError as e:
            raise InternalError(f"Not implemented error: {str(e)}")
        except (TypeError, ValueError) as e:
            raise BadRequestError(f"Failed to process mm items: {str(e)}")
        except Exception as e:
            raise InternalError(f"Failed to process mm items: {str(e)}")

        if len(items_per_req) != len(requests) or any(n <= 0 for n in items_per_req):
            raise InternalError(
                f"Invalid batch layout {items_per_req} for {len(requests)} requests"
            )

        if encoder_metrics_collector is not None and not is_health_check:
            encoder_metrics_collector.observe_preprocess(
                time.perf_counter() - preprocess_start,
                modality=modality_str,
            )
            for item_count in items_per_req:
                encoder_metrics_collector.observe_mm_items_per_request(
                    item_count, modality=modality_str
                )
            encoder_metrics_collector.observe_mm_items_per_batch(
                sum(items_per_req), modality=modality_str
            )
        target = self.model.thinker if hasattr(self.model, "thinker") else self.model
        get_feature_fn = getattr(target, f"get_{modality_str}_feature")

        mm_inputs = preprocess_result.mm_inputs
        grid_thw = preprocess_result.grid_thw
        token_counts = preprocess_result.token_counts
        mm_feature = _convert(_get_mm_feature(mm_inputs, modality))
        num_items = len(grid_thw)
        if num_items != sum(items_per_req):
            raise InternalError(
                f"Batch layout {items_per_req} expects {sum(items_per_req)} "
                f"grids, but the processor produced {num_items}"
            )
        if len(token_counts) != num_items:
            raise InternalError(
                f"Preprocessor returned {len(token_counts)} token counts for "
                f"{num_items} {modality_str} grid entries"
            )

        str_mm_hashes = None
        if use_global_cache:
            # Hashes must be grid-space per request (a leaf-space list would
            # size-mismatch rank>0's mask and deadlock TP); validate on every
            # rank so a bad request fails symmetrically before any collective.
            per_req_hashes = [req.get("hashes") for req in requests]
            mm_hashes = None
            if all(h is not None for h in per_req_hashes):
                for req, hashes, n in zip(requests, per_req_hashes, items_per_req):
                    if len(hashes) != n:
                        raise BadRequestError(
                            f"User-supplied hashes length {len(hashes)} != grid "
                            f"count {n} for req {req['req_id']}; hashes must be "
                            f"grid-space (1 per encoder grid entry)."
                        )
            if self.rank == 0:
                # Caller hints cannot replace the actual encoder-input identity.
                mm_hashes = self._calculate_hashes_from_features(
                    mm_feature, preprocess_result, modality
                )
                # Embedding stores use string cache keys.
                str_mm_hashes = [h.hex() for h in mm_hashes]

        return EncodeContext(
            req_id=requests[0]["req_id"],
            modality=modality,
            preprocess_result=preprocess_result,
            get_feature_fn=get_feature_fn,
            mm_feature=mm_feature,
            num_items=num_items,
            items_per_req=items_per_req,
            aux_data=_build_mm_aux_data(mm_inputs, self.model_type),
            str_mm_hashes=str_mm_hashes,
            use_global_cache=use_global_cache,
            is_health_check=is_health_check,
        )

    async def _prepare_encode_context_on_all_ranks(
        self,
        requests: List[dict],
        modality: Modality,
        *,
        use_global_cache: bool,
        is_health_check: bool = False,
    ) -> EncodeContext:
        """Prepare one context consistently before TP ranks enter model forward."""
        ctx = None
        local_error = None
        error_phase = 0
        try:
            ctx = await self._prepare_encode_context(
                requests,
                modality,
                use_global_cache=use_global_cache,
                is_health_check=is_health_check,
            )
        except Exception as e:
            local_error = e
            error_phase = 1

        if local_error is None:
            try:
                assert ctx is not None
                await self._publish_preprocess_metadata(ctx, requests)
            except Exception as e:
                local_error = e
                error_phase = 2

        if local_error is None:
            assert ctx is not None
            layout_digest = _preprocess_layout_digest(ctx)
        else:
            layout_digest = (0, 0)
        statuses = self._sync_tp_prepare_status(
            local_error,
            error_phase=error_phase,
            layout_digest=layout_digest,
        )

        expected_layout = tuple(statuses[0][2:].tolist())
        mismatch_rank = next(
            (
                rank
                for rank, rank_status in enumerate(statuses[1:], start=1)
                if tuple(rank_status[2:].tolist()) != expected_layout
            ),
            None,
        )
        if mismatch_rank is not None:
            raise InternalError(
                "Encoder preprocessing produced inconsistent layouts across TP "
                f"ranks 0 and {mismatch_rank}"
            )

        assert ctx is not None
        return ctx

    def _sync_tp_prepare_status(
        self,
        local_error: Optional[Exception],
        *,
        error_phase: int,
        layout_digest: tuple[int, int],
    ) -> List[torch.Tensor]:
        """Raise the same preparation error on every TP rank."""
        tp_group = get_parallel().tp_group
        error_code = (
            int(
                local_error.code
                if isinstance(local_error, MMError)
                else HTTPStatus.INTERNAL_SERVER_ERROR
            )
            if local_error is not None
            else 0
        )
        local_status = torch.tensor(
            [error_code, error_phase, *layout_digest], dtype=torch.int64
        )
        statuses = [torch.empty_like(local_status) for _ in range(tp_group.world_size)]
        if tp_group.world_size > 1:
            torch.distributed.all_gather(
                statuses,
                local_status,
                group=tp_group.cpu_group,
            )
        else:
            statuses[0].copy_(local_status)

        failures = [
            (
                rank,
                int(rank_status[0].item()),
                int(rank_status[1].item()),
            )
            for rank, rank_status in enumerate(statuses)
            if rank_status[0].item() != 0
        ]
        if not failures:
            return statuses

        errors = (
            gather_errors(
                tp_group, str(local_error) if local_error is not None else None
            )
            if tp_group.world_size > 1
            else [str(local_error)]
        )
        rank, failure_code, failure_phase = next(
            (
                (rank, rank_error_code, rank_error_phase)
                for rank, rank_error_code, rank_error_phase in failures
                if rank_error_code != HTTPStatus.BAD_REQUEST
            ),
            failures[0],
        )
        phase = (
            "Encoder metadata publication"
            if failure_phase == 2
            else "Encoder preprocessing"
        )
        message = f"{phase} failed on TP rank {rank}: {errors[rank]}"
        if failure_code == HTTPStatus.BAD_REQUEST:
            raise BadRequestError(message)
        raise InternalError(message)

    def _broadcast_global_cache_mask(self, mask_tensor: torch.Tensor):
        if get_parallel().tp_size > 1:
            torch.distributed.broadcast(
                mask_tensor,
                src=0,
                group=self.global_cache_tp_group,
            )

    async def _lookup_global_cache(
        self,
        ctx: EncodeContext,
    ) -> Tuple[List[int], List[int]]:
        if self.rank == 0:
            try:
                exist_mask = await self.mm_global_cache.batch_is_exist(
                    ctx.str_mm_hashes
                )
            except Exception:
                logger.exception(
                    "Global multimodal cache lookup failed for req %s; "
                    "falling back to ViT",
                    ctx.req_id,
                )
                exist_mask = [False] * ctx.num_items
            mask_tensor = torch.tensor(
                [1 if e else 0 for e in exist_mask], dtype=torch.int32
            )
        else:
            mask_tensor = torch.zeros(ctx.num_items, dtype=torch.int32)

        self._broadcast_global_cache_mask(mask_tensor)

        exist_mask = [m.item() == 1 for m in mask_tensor]
        missing_indices = [i for i, e in enumerate(exist_mask) if not e]
        hit_indices = [i for i, e in enumerate(exist_mask) if e]
        return missing_indices, hit_indices

    def _prefetch_global_cache_hits(
        self,
        ctx: EncodeContext,
        hit_indices: List[int],
    ) -> Tuple[List[str], bool]:
        if self.rank != 0 or not hit_indices:
            return [], False

        hit_hashes = [ctx.str_mm_hashes[i] for i in hit_indices]
        hit_tokens = [ctx.preprocess_result.token_counts[i] for i in hit_indices]
        try:
            self.mm_global_cache.prefetch(
                ctx.req_id, hit_hashes, hit_tokens, ctx.modality
            )
        except Exception:
            logger.exception(
                "Global multimodal cache prefetch failed for req %s; "
                "falling back to ViT",
                ctx.req_id,
            )
            return [], True
        return hit_hashes, False

    async def _wait_global_cache_prefetch(
        self,
        ctx: EncodeContext,
        hit_indices: List[int],
        hit_hashes: List[str],
        prefetch_failed: bool,
    ) -> List[int]:
        fallback_mask = torch.zeros(ctx.num_items, dtype=torch.int32)
        if self.rank == 0 and hit_indices:
            if prefetch_failed:
                for idx in hit_indices:
                    fallback_mask[idx] = 1
            else:
                try:

                    async def _wait_prefetch():
                        while not self.mm_global_cache.check_prefetch_progress(
                            ctx.req_id
                        ):
                            await asyncio.sleep(0.005)

                    await asyncio.wait_for(_wait_prefetch(), timeout=60.0)

                    for i, idx in enumerate(hit_indices):
                        if not self.mm_global_cache.has_local_embedding(hit_hashes[i]):
                            fallback_mask[idx] = 1
                    num_partial_fail = int(fallback_mask.sum().item())
                    if num_partial_fail > 0:
                        logger.warning(
                            f"Req {ctx.req_id}: {num_partial_fail}/{len(hit_indices)} "
                            f"cache-hit items failed to load, falling back to ViT"
                        )
                except Exception as e:
                    logger.error(
                        f"Prefetch failed for req {ctx.req_id}: {e}. "
                        f"Falling back to ViT for {len(hit_indices)} hit items."
                    )
                    for idx in hit_indices:
                        fallback_mask[idx] = 1

        self._broadcast_global_cache_mask(fallback_mask)
        fallback_indices = [
            i for i in range(ctx.num_items) if fallback_mask[i].item() == 1
        ]
        return fallback_indices

    def _stage_global_cache_slices(
        self,
        ctx: EncodeContext,
        indices: List[int],
        slices: List[torch.Tensor],
    ) -> Tuple[List[str], List[Any]]:
        """Stage cache insert data without making cache failure fatal."""
        if not slices:
            return [], []
        hashes = [ctx.str_mm_hashes[i] for i in indices]
        try:
            handles = self.mm_global_cache.store_to_pool_async(
                hashes, slices, ctx.modality
            )
        except Exception:
            logger.exception(
                "Global multimodal cache staging failed for req %s; skipping insert",
                ctx.req_id,
            )
            return [], []
        return hashes, handles

    def _launch_global_cache_insert(
        self,
        ctx: EncodeContext,
        hashes: List[str],
        d2h_handles: List[Any],
    ):
        if not hashes:
            return

        async def _background_insert():
            try:
                await asyncio.to_thread(
                    self.mm_global_cache.wait_store_to_pool,
                    d2h_handles,
                )
                await asyncio.to_thread(
                    self.mm_global_cache.insert_batch,
                    hashes,
                    ctx.modality,
                )
            except Exception:
                logger.exception(
                    "Global multimodal cache insert failed for req %s", ctx.req_id
                )

        self._create_background_task(_background_insert())

    @staticmethod
    def _as_2d_tensor(tensor: torch.Tensor) -> torch.Tensor:
        if tensor.ndim != 2:
            tensor = tensor.reshape(-1, tensor.shape[-1])
        return tensor

    def _assemble_global_cache_cpu(
        self,
        ctx: EncodeContext,
        hit_indices: List[int],
        missing_indices: List[int],
        fallback_indices: List[int],
        new_slices: List[torch.Tensor],
        fallback_slices: List[torch.Tensor],
    ) -> torch.Tensor:
        miss_slice_pos = {idx: pos for pos, idx in enumerate(missing_indices)}
        fallback_slice_pos = {idx: pos for pos, idx in enumerate(fallback_indices)}
        fallback_index_set = set(fallback_indices)
        token_counts = ctx.preprocess_result.token_counts
        dim = self.mm_global_cache.get_embedding_dim(ctx.modality)

        mm_embedding = torch.empty(
            (sum(token_counts), dim),
            dtype=self._embedding_dtype,
            pin_memory=True,
        )

        hit_view_hashes = [
            ctx.str_mm_hashes[idx]
            for idx in hit_indices
            if idx not in fallback_index_set
        ]
        hit_views = {}
        try:
            if hit_view_hashes:
                cached_slice_lists = self.mm_global_cache.get_pool_views(
                    hit_view_hashes
                )
                for h, slices in zip(hit_view_hashes, cached_slice_lists):
                    if slices is None:
                        raise InternalError(
                            f"Cached embedding {h} not available for req {ctx.req_id}"
                        )
                    hit_views[h] = slices

            offset = 0
            for idx, num_tokens in enumerate(token_counts):
                if idx in miss_slice_pos:
                    src = self._as_2d_tensor(new_slices[miss_slice_pos[idx]])
                    mm_embedding[offset : offset + num_tokens].copy_(
                        src, non_blocking=True
                    )
                elif idx in fallback_slice_pos:
                    src = self._as_2d_tensor(fallback_slices[fallback_slice_pos[idx]])
                    mm_embedding[offset : offset + num_tokens].copy_(
                        src, non_blocking=True
                    )
                else:
                    copied = 0
                    for view in hit_views[ctx.str_mm_hashes[idx]]:
                        n = view.shape[0]
                        mm_embedding[offset + copied : offset + copied + n].copy_(view)
                        copied += n
                offset += num_tokens

            if is_epd_accelerator(self.device):
                current_platform.synchronize()
            return mm_embedding
        finally:
            if hit_view_hashes:
                self.mm_global_cache.release_pool_views(hit_view_hashes)

    def _assemble_global_cache_gpu(
        self,
        ctx: EncodeContext,
        missing_indices: List[int],
        fallback_indices: List[int],
        new_slices: List[torch.Tensor],
        fallback_slices: List[torch.Tensor],
    ) -> torch.Tensor:
        miss_slice_pos = {idx: pos for pos, idx in enumerate(missing_indices)}
        fallback_slice_pos = {idx: pos for pos, idx in enumerate(fallback_indices)}
        token_counts = ctx.preprocess_result.token_counts
        embedding_dim = self.mm_global_cache.get_embedding_dim(ctx.modality)
        mm_embedding = torch.empty(
            (sum(token_counts), embedding_dim),
            dtype=self._embedding_dtype,
            device=self.device,
        )

        offset = 0
        copy_handles = []
        for idx, num_tokens in enumerate(token_counts):
            if idx in miss_slice_pos:
                mm_embedding[offset : offset + num_tokens].copy_(
                    new_slices[miss_slice_pos[idx]],
                    non_blocking=True,
                )
            elif idx in fallback_slice_pos:
                mm_embedding[offset : offset + num_tokens].copy_(
                    fallback_slices[fallback_slice_pos[idx]],
                    non_blocking=True,
                )
            else:
                handle = self.mm_global_cache.load_to_device_async(
                    ctx.str_mm_hashes[idx], mm_embedding, offset
                )
                if handle is None:
                    raise InternalError(
                        f"Cached embedding {ctx.str_mm_hashes[idx]} disappeared "
                        f"during assembly for req {ctx.req_id}"
                    )
                copy_handles.append(handle)
            offset += num_tokens

        self.mm_global_cache.wait_load_to_device(copy_handles)
        if is_epd_accelerator(mm_embedding.device):
            current_platform.synchronize()
        return mm_embedding

    async def _compute_global_cache_embedding(
        self,
        ctx: EncodeContext,
        *,
        keep_on_gpu: bool,
    ) -> Optional[torch.Tensor]:
        """Resolve cache hits, compute misses, assemble output, and insert misses."""
        missing_indices, hit_indices = await self._lookup_global_cache(ctx)
        hit_hashes, prefetch_failed = self._prefetch_global_cache_hits(ctx, hit_indices)

        new_slices = []
        if missing_indices:
            new_slices = self._encode_missing(
                ctx.mm_feature,
                ctx.preprocess_result,
                missing_indices,
                ctx.modality,
                ctx.get_feature_fn,
            )

        miss_hashes = []
        miss_d2h_handles = []
        # The CPU output path starts D2H staging before waiting for cache-hit loads.
        if self.rank == 0 and new_slices and not keep_on_gpu:
            miss_hashes, miss_d2h_handles = self._stage_global_cache_slices(
                ctx, missing_indices, new_slices
            )

        fallback_indices = await self._wait_global_cache_prefetch(
            ctx, hit_indices, hit_hashes, prefetch_failed
        )

        fallback_slices = []
        fallback_hashes = []
        fallback_d2h_handles = []
        if fallback_indices:
            logger.info(
                f"Req {ctx.req_id}: All ranks running ViT fallback "
                f"for {len(fallback_indices)} items."
            )
            fallback_slices = self._encode_missing(
                ctx.mm_feature,
                ctx.preprocess_result,
                fallback_indices,
                ctx.modality,
                ctx.get_feature_fn,
            )
            if self.rank == 0 and not keep_on_gpu:
                fallback_hashes, fallback_d2h_handles = self._stage_global_cache_slices(
                    ctx, fallback_indices, fallback_slices
                )

        if self.rank == 0:
            if keep_on_gpu:
                # Start staging newly computed GPU slices into the CPU cache
                # pool asynchronously before assembling the GPU output.
                if new_slices:
                    miss_hashes, miss_d2h_handles = self._stage_global_cache_slices(
                        ctx, missing_indices, new_slices
                    )
                if fallback_slices:
                    fallback_hashes, fallback_d2h_handles = (
                        self._stage_global_cache_slices(
                            ctx, fallback_indices, fallback_slices
                        )
                    )
                mm_embedding = self._assemble_global_cache_gpu(
                    ctx,
                    missing_indices,
                    fallback_indices,
                    new_slices,
                    fallback_slices,
                )
            else:
                mm_embedding = self._assemble_global_cache_cpu(
                    ctx,
                    hit_indices,
                    missing_indices,
                    fallback_indices,
                    new_slices,
                    fallback_slices,
                )

            self._launch_global_cache_insert(
                ctx,
                miss_hashes + fallback_hashes,
                miss_d2h_handles + fallback_d2h_handles,
            )
            return mm_embedding

        return None

    async def _compute_direct_embedding(
        self,
        ctx: EncodeContext,
        *,
        keep_on_gpu: bool,
    ) -> torch.Tensor:
        """Compute without global cache, optionally using the prefix MM cache."""
        modality = ctx.modality
        modality_str = modality.name.lower()
        try:
            mm_embedding = None
            mm_hash = None

            mm_items = self._build_model_mm_items(
                ctx.mm_feature,
                ctx.preprocess_result,
                list(range(ctx.num_items)),
                modality,
            )

            cache_hit = False
            # The prefix cache hashes the whole request; a fused multi-request
            # batch has no per-request key, so only N=1 contexts use it.
            use_mm_cache = (
                get_mm().enable_prefix_mm_cache
                and not ctx.is_health_check
                and not keep_on_gpu
                and len(ctx.items_per_req) == 1
            )
            if use_mm_cache:
                for mm_item in mm_items:
                    mm_item.set_pad_value()
                mm_hashes = [mm_item.cache_key for mm_item in mm_items]
                mm_hash = MultiModalStaticCache.combine_hashes(mm_hashes)
                async with self.mm_cache_lock:
                    mm_cache = self.mm_cache.get(mm_hashes, combined_hash=mm_hash)
                    if mm_cache is not None:
                        mm_embedding = mm_cache.embedding
                        cache_hit = True

            if mm_embedding is None:

                def _run_direct_forward_sync() -> torch.Tensor:
                    dev = getattr(self, "device", None)
                    if isinstance(dev, torch.device) and dev.type == "cuda":
                        torch.cuda.set_device(dev)
                    forward_start = time.perf_counter()
                    with self._get_model_forward_lock(), torch.inference_mode():
                        out: torch.Tensor = ctx.get_feature_fn(mm_items)
                        if not keep_on_gpu:
                            out = out.cpu()
                    if len(out.shape) != 2:
                        out = out.reshape(-1, out.shape[-1])
                    if (
                        encoder_metrics_collector is not None
                        and not ctx.is_health_check
                    ):
                        encoder_metrics_collector.observe_model_forward(
                            time.perf_counter() - forward_start, modality=modality_str
                        )
                    return out

                vit_exec = getattr(self, "_vit_gpu_executor", None)
                if vit_exec is not None:
                    mm_embedding = await asyncio.get_running_loop().run_in_executor(
                        vit_exec, _run_direct_forward_sync
                    )
                else:
                    mm_embedding = _run_direct_forward_sync()

            try:
                self._validate_embedding_token_count(ctx, mm_embedding)
            except InternalError:
                # Old releases could cache a malformed result before the
                # outer validation ran. Do not make that entry permanently
                # poison every request for the same media.
                if cache_hit:
                    async with self.mm_cache_lock:
                        self.mm_cache.free(mm_hash, None)
                raise

            # Per-request cache hit metrics: tokens = embedding rows.
            if use_mm_cache and encoder_metrics_collector is not None:
                total_tokens = int(mm_embedding.shape[0])
                hit_tokens = total_tokens if cache_hit else 0
                encoder_metrics_collector.record_cache_tokens(
                    hit_tokens, total_tokens, modality=modality_str
                )
                encoder_metrics_collector.record_cache_files(
                    len(mm_items) if cache_hit else 0,
                    len(mm_items),
                    modality=modality_str,
                )

            if use_mm_cache:
                async with self.mm_cache_lock:
                    entries_before = len(self.mm_cache)
                    already_present = self.mm_cache.has(mm_hash)
                    inserted = self.mm_cache.set(
                        mm_hash, EmbeddingResult(embedding=mm_embedding)
                    )
                    entries_after = len(self.mm_cache)
                    if encoder_metrics_collector is not None:
                        added = 0 if already_present else (1 if inserted else 0)
                        evictions = max(0, added - (entries_after - entries_before))
                        if evictions > 0:
                            encoder_metrics_collector.inc_cache_evictions(
                                modality=modality_str, count=evictions
                            )
                        encoder_metrics_collector.set_cache_state(
                            self.mm_cache.current_size, entries_after
                        )

            if (
                not keep_on_gpu
                and modality == Modality.VIDEO
                and ctx.preprocess_result.mm_inputs.get("video_audio_features")
            ):
                target = (
                    self.model.thinker if hasattr(self.model, "thinker") else self.model
                )
                encode_video_audio_fn = getattr(target, "encode_video_audio", None)
                if encode_video_audio_fn is not None:
                    audio_forward_start = time.perf_counter()
                    audio_embedding = encode_video_audio_fn(
                        ctx.preprocess_result.mm_inputs
                    )
                    if (
                        encoder_metrics_collector is not None
                        and not ctx.is_health_check
                    ):
                        encoder_metrics_collector.observe_model_forward(
                            time.perf_counter() - audio_forward_start, modality="audio"
                        )
                    if audio_embedding is not None:
                        ctx.aux_data["video_audio_embedding"] = audio_embedding
                else:
                    logger.warning(
                        "Videos carry audio tracks but model has no "
                        "encode_video_audio; dropping audio for EPD encoding."
                    )

            return mm_embedding
        except BadRequestError as e:
            raise BadRequestError(f"Bad request error: {str(e)}")
        except Exception as e:
            raise InternalError(f"Internal encoding error: {str(e)}")

    async def _compute_embedding(
        self,
        ctx: EncodeContext,
        *,
        keep_on_gpu: bool,
    ) -> Optional[torch.Tensor]:
        """Compute one flattened request with global cache as an optional stage."""
        if ctx.use_global_cache:
            mm_embedding = await self._compute_global_cache_embedding(
                ctx, keep_on_gpu=keep_on_gpu
            )
            if mm_embedding is not None:
                self._validate_embedding_token_count(ctx, mm_embedding)
            return mm_embedding
        return await self._compute_direct_embedding(ctx, keep_on_gpu=keep_on_gpu)

    @staticmethod
    def _validate_embedding_token_count(
        ctx: EncodeContext, mm_embedding: torch.Tensor
    ) -> None:
        expected_tokens = sum(ctx.preprocess_result.token_counts)
        if mm_embedding.shape[0] != expected_tokens:
            raise InternalError(
                f"Encoder produced {mm_embedding.shape[0]} tokens, but "
                f"preprocessor metadata expected {expected_tokens}"
            )

    async def _publish_preprocess_metadata(
        self, ctx: EncodeContext, requests: List[dict]
    ) -> None:
        """Publish each request's size after preprocessing, before model forward."""
        if self.rank != 0:
            return
        embedding_dim = self._embedding_dims[ctx.modality]
        item_offset = 0
        for request, item_count in zip(requests, ctx.items_per_req):
            item_end = item_offset + item_count
            token_count = sum(ctx.preprocess_result.token_counts[item_offset:item_end])
            req_id = request["req_id"]
            state = self._require_active_encode_state(req_id)
            state.embedding_data = EmbeddingData(
                req_id,
                request["num_parts"],
                request["part_idx"],
                ctx.preprocess_result.grid_thw[item_offset:item_end],
                ctx.modality,
                embedding_shape=[token_count, embedding_dim],
                dtype=self._embedding_dtype,
            )
            await meta_registry.publish(
                req_id,
                token_count * embedding_dim * self._element_size,
                token_count,
                embedding_dim,
            )
            item_offset = item_end

    async def _send(
        self,
        embedding: torch.Tensor,
        mm_data: EmbeddingData,
        url: str,
        session_id=None,
        buffer_address=None,
    ):
        if get_disagg().encoder_transfer_backend == "mooncake":
            # Encode is synchronous, so mm_data was staged before /encode returned.
            req_id = mm_data.req_id
            if embedding is None:
                raise InternalError(
                    f"No embedding available for Mooncake GPU-direct transfer: {req_id}"
                )

            expected_nbytes = mm_data.shape[0] * mm_data.shape[1] * self._element_size
            assert embedding.nbytes == expected_nbytes, (
                f"Embedding size mismatch for {req_id}: "
                f"actual={embedding.nbytes}, expected={expected_nbytes} "
                f"(shape={mm_data.shape}, element_size={self._element_size})"
            )

            # Fall back to a per-send registration only if the shared one failed.
            engine = self._ensure_mooncake_engine()
            mr_already_registered = mm_data._mr_ptr == embedding.data_ptr()
            if not mr_already_registered:
                engine.register(embedding.data_ptr(), embedding.nbytes)
            transfer_error = None
            try:
                _t_xfer_start = time.monotonic()
                xfer_ret = await self._run_mooncake_transfer(
                    session_id,
                    embedding.data_ptr(),
                    buffer_address,
                    embedding.nbytes,
                )
            except BaseException as error:
                transfer_error = error
                raise
            finally:
                if not mr_already_registered:
                    try:
                        engine.deregister(embedding.data_ptr())
                    except Exception:
                        if transfer_error is None:
                            raise
                        logger.exception(
                            "Per-send MR deregistration also failed for %s; "
                            "preserving the transfer error",
                            req_id,
                        )
            xfer_ms = (time.monotonic() - _t_xfer_start) * 1000.0
            if encoder_metrics_collector is not None:
                encoder_metrics_collector.observe_transfer(
                    xfer_ms / 1000.0, backend="mooncake"
                )
            if xfer_ret < 0:
                raise InternalError(
                    f"Mooncake transfer_sync failed for {req_id} "
                    f"(session={session_id}, nbytes={embedding.nbytes}, "
                    f"ret={xfer_ret})"
                )
            # Emit at INFO for slow transfers or per-send registrations.
            if xfer_ms > 200.0 or not mr_already_registered:
                logger.info(
                    f"[{req_id}] mooncake transfer_sync={xfer_ms:.1f}ms "
                    f"nbytes={embedding.nbytes} shared_mr={mr_already_registered}"
                )

            # Sibling ranks re-read mm_data here; meta_registry owns the release.

        # Send ack/data
        endpoint = NetworkAddress.parse(url).to_tcp()
        logger.info(f"{endpoint = }")

        # Only metadata crosses the control socket. Mooncake already wrote the embedding.
        serialized_data = mm_data.encode_metadata()
        buffer = None
        if (
            get_disagg().encoder_transfer_backend != "mooncake"
            and mm_data.error_msg is None
        ):
            embedding_tensor = TensorWrapper(mm_data.embedding)
            buffer = embedding_tensor.__buffer__()

        transfer_start = time.perf_counter()
        if self.transfer_backend == "zmq_to_scheduler" and url is not None:
            lock = self.scheduler_send_locks.get(endpoint)
            if lock is None:
                lock = asyncio.Lock()
                self.scheduler_send_locks[endpoint] = lock

            async with lock:
                sock = self.scheduler_send_sockets.get(endpoint)
                if sock is None:
                    sock = self.context.socket(zmq.PUSH)
                    config_socket(sock, zmq.PUSH)
                    sock.setsockopt(zmq.IMMEDIATE, 1)
                    sock.setsockopt(zmq.SNDTIMEO, int(self.send_timeout * 1000))
                    sock.connect(endpoint)
                    self.scheduler_send_sockets[endpoint] = sock
                try:
                    frames = (
                        [serialized_data, buffer]
                        if buffer is not None
                        else [serialized_data]
                    )
                    tracker = await sock.send_multipart(frames, copy=False, track=True)
                except Exception:
                    if self.scheduler_send_sockets.get(endpoint) is sock:
                        self.scheduler_send_sockets.pop(endpoint, None)
                    sock.close(linger=0)
                    raise

            # MessageTracker.wait() protects the zero-copy source buffer; it
            # is not a receiver acknowledgement. Waiting under the per-peer
            # lock serialized every large embedding on that TCP connection.
            # Queue sends in order under the lock, then wait for buffer
            # ownership independently so libzmq can pipeline the connection.
            try:
                await await_task_completion_on_cancel(
                    asyncio.get_running_loop().run_in_executor(
                        None, tracker.wait, self.send_timeout
                    ),
                    f"ZMQ transfer for req_id={mm_data.req_id}",
                )
            except Exception:
                if self.scheduler_send_sockets.get(endpoint) is sock:
                    self.scheduler_send_sockets.pop(endpoint, None)
                    sock.close(linger=0)
                raise

            if encoder_metrics_collector is not None:
                encoder_metrics_collector.observe_transfer(
                    time.perf_counter() - transfer_start,
                    backend=self.transfer_backend,
                )
            return

        # Per-request sockets remain for zmq_to_tokenizer and legacy direct
        # scheduler sends. Scheduler URL sends use persistent sockets above.
        def send_with_socket():
            sock = self.sync_context.socket(zmq.PUSH)
            config_socket(sock, zmq.PUSH)
            sock.setsockopt(zmq.IMMEDIATE, 1)
            sock.setsockopt(zmq.SNDTIMEO, int(self.send_timeout * 1000))
            try:
                sock.connect(endpoint)
                if buffer is not None:
                    tracker = sock.send_multipart(
                        [serialized_data, buffer], copy=False, track=True
                    )
                else:
                    tracker = sock.send_multipart(
                        [serialized_data], copy=False, track=True
                    )
                tracker.wait(timeout=self.send_timeout)
            finally:
                sock.close(linger=5000)

        await await_task_completion_on_cancel(
            asyncio.get_running_loop().run_in_executor(self.executor, send_with_socket),
            f"ZMQ transfer for req_id={mm_data.req_id}",
        )
        if (
            encoder_metrics_collector is not None
            and get_disagg().encoder_transfer_backend != "mooncake"
        ):
            encoder_metrics_collector.observe_transfer(
                time.perf_counter() - transfer_start,
                backend=get_disagg().encoder_transfer_backend,
            )

    async def _run_mooncake_transfer(
        self,
        session_id,
        source_address: int,
        destination_address: int,
        size: int,
    ) -> int:
        """Keep the send active until its blocking transfer stops using the MR."""
        # Event-loop shutdown cancels all Tasks, including shielded Tasks.
        # Await the executor Future directly to keep the MR live until completion.
        engine = self._ensure_mooncake_engine()
        return await await_task_completion_on_cancel(
            asyncio.get_running_loop().run_in_executor(
                None,
                engine.transfer_sync,
                session_id,
                source_address,
                destination_address,
                size,
            ),
            f"Mooncake transfer to session={session_id}",
        )

    def _register_shared_mr(self, mm_data: EmbeddingData, embedding: torch.Tensor):
        """Register one MR shared by every rank's /send; _send re-registers on failure."""
        try:
            self._ensure_mooncake_engine().register(
                embedding.data_ptr(), embedding.nbytes
            )
            mm_data._mr_ptr = embedding.data_ptr()
        except Exception as reg_err:
            logger.warning(
                f"Shared-MR register failed for {mm_data.req_id}, "
                f"falling back to per-/send register: {reg_err}"
            )

    def _deregister_shared_mr(self, mm_data: EmbeddingData) -> None:
        if mm_data._mr_ptr is None:
            return
        try:
            self._ensure_mooncake_engine().deregister(mm_data._mr_ptr)
        except Exception as dereg_err:
            logger.warning(
                f"Shared-MR deregister failed for {mm_data.req_id}: {dereg_err}"
            )
        finally:
            mm_data._mr_ptr = None

    def _stage_embeddings(
        self,
        ctx: EncodeContext,
        requests: List[dict],
        mm_embedding: Optional[torch.Tensor],
        *,
        keep_on_gpu: bool,
    ) -> List[Tuple[int, int, int, Optional[str], Optional[int]]]:
        """Split the fused embedding per request and stage one EmbeddingData each.

        Per-request token ranges are contiguous in flatten order, so each
        staged embedding is a slice of the batch tensor.
        """
        if self.rank != 0:
            return [(0, 0, 0, None, None)] * len(requests)
        if mm_embedding is None:
            raise InternalError(f"Rank 0 produced no embedding for {ctx.req_id}")

        results = []
        staged_embeddings = []
        try:
            item_offset = 0
            token_offset = 0
            for req, num_items in zip(requests, ctx.items_per_req):
                item_end = item_offset + num_items
                num_tokens = sum(
                    ctx.preprocess_result.token_counts[item_offset:item_end]
                )
                embedding = mm_embedding[token_offset : token_offset + num_tokens]
                if keep_on_gpu and len(requests) > 1:
                    # A view would pin the whole batch tensor until the last transfer.
                    embedding = embedding.clone()
                req_aux_data = dict(ctx.aux_data)
                for key in _PER_ITEM_AUX_KEYS:
                    if ctx.aux_data.get(key) is not None:
                        req_aux_data[key] = ctx.aux_data[key][item_offset:item_end]
                mm_data = EmbeddingData(
                    req["req_id"],
                    req["num_parts"],
                    req["part_idx"],
                    ctx.preprocess_result.grid_thw[item_offset:item_end],
                    ctx.modality,
                    embedding,
                    **req_aux_data,
                )
                # Global-cache embeddings keep registering per /send instead.
                if keep_on_gpu and not ctx.use_global_cache:
                    self._register_shared_mr(mm_data, embedding)
                staged_embeddings.append(mm_data)
                results.append(
                    (
                        embedding.nbytes,
                        embedding.shape[0],
                        embedding.shape[1],
                        None,
                        None,
                    )
                )
                item_offset = item_end
                token_offset += num_tokens

            # transfer_sync bypasses device streams, so device writes (forward and
            # the per-request clones) must land before /send reads the buffers.
            if keep_on_gpu and is_epd_accelerator(mm_embedding.device):
                current_platform.synchronize()
            self._stage_embedding_batch(staged_embeddings)
            return results
        except BaseException:
            for mm_data in staged_embeddings:
                self._deregister_shared_mr(mm_data)
            raise

    def _stage_errors(
        self, requests: List[dict], modality: Modality, exc: Exception
    ) -> List[Tuple[int, int, int, Optional[str], Optional[int]]]:
        """Stage one error EmbeddingData per request so /send reports the failure."""
        code = (
            exc.code if isinstance(exc, MMError) else HTTPStatus.INTERNAL_SERVER_ERROR
        )
        msg = str(exc)
        logger.error(f"Rank {self.rank} encode failed: {msg} {code = }", exc_info=True)
        if self.rank == 0:
            for req in requests:
                self._stage_embedding(
                    EmbeddingData(
                        req["req_id"],
                        req["num_parts"],
                        req["part_idx"],
                        None,
                        modality,
                        error_msg=msg,
                        error_code=code,
                    )
                )
        return [(0, 0, 0, msg, code)] * len(requests)

    async def batch_encode(
        self, requests: List[dict], modality: Modality
    ) -> List[Tuple[int, int, int, Optional[str], Optional[int]]]:
        """Encode requests through one fused pipeline; encode() is the N=1 case.

        Fuse-or-not is EncoderScheduler policy, not an API fork. Health probes
        bypass caches and stage on CPU so completion confirms a model forward.
        """
        states = [self._acquire_encode_ref(req["req_id"]) for req in requests]
        is_health_check = all(
            is_health_check_request(req["req_id"]) for req in requests
        )
        use_mooncake = bool(
            getattr(self, "use_mooncake", False)
            or getattr(self, "transfer_backend", None) == "mooncake"
        )
        tp_size = getattr(self, "tp_size", None)
        if tp_size is None:
            tp_size = get_parallel().tp_size
        if is_health_check and use_mooncake and tp_size == 1:
            self._init_cache_only_pipeline()
        keep_on_gpu = use_mooncake and not is_health_check
        use_global_cache = (
            bool(
                getattr(
                    self, "mm_global_cache_enabled", self.mm_global_cache is not None
                )
            )
            and getattr(self, "mm_global_cache", None) is not None
            and not is_health_check
        )
        try:
            if self.rank == 0:
                async with encode_state_condition:
                    encode_state_condition.notify_all()
            ctx = None
            identities = None
            if (
                self.identity_processor is not None
                and modality == Modality.IMAGE
                and tp_size == 1
            ):
                ctx, identities = await self._prepare_identity_context(
                    requests,
                    use_global_cache=use_global_cache,
                    is_health_check=is_health_check,
                )
            if ctx is not None:
                # Sizes are known from the headers: publish before decoding.
                await self._publish_preprocess_metadata(ctx, requests)
                mm_embedding = await self._compute_identity_embedding(
                    ctx, identities, keep_on_gpu=keep_on_gpu
                )
            else:
                ctx = await self._prepare_encode_context_on_all_ranks(
                    requests,
                    modality,
                    use_global_cache=use_global_cache,
                    is_health_check=is_health_check,
                )
                mm_embedding = await self._compute_embedding(
                    ctx, keep_on_gpu=keep_on_gpu
                )

            if not is_health_check:
                await self._maybe_step_profiler(len(requests))

            return self._stage_embeddings(
                ctx, requests, mm_embedding, keep_on_gpu=keep_on_gpu
            )
        except Exception as e:
            return self._stage_errors(requests, modality, e)
        finally:
            for state in states:
                await self._release_encode_ref(state)

    # ------------------------------------------------------------------
    # Identity-first & stateless cache_only image path
    # ------------------------------------------------------------------

    def _image_identity(self, item):
        """IO worker: (snapshot, config, grid, item_hash) or None."""
        content_hash = item.get("content_hash") if isinstance(item, dict) else None
        try:
            return self.identity_processor.epd_image_identity(item, content_hash)
        except ValueError as e:
            raise BadRequestError(str(e)) from e

    async def _prepare_identity_context(
        self,
        requests: List[dict],
        *,
        use_global_cache: bool = True,
        is_health_check: bool = False,
    ):
        """Identify every image of the batch from its header.

        Returns (ctx, identities), or (None, None) when some image can only be
        sized by full preprocessing; the batch then takes the generic path.
        """
        leaves_per_req = [
            EncoderPreprocessor._flatten_nested_items(req["mm_items"])
            for req in requests
        ]
        items_per_req = [len(leaves) for leaves in leaves_per_req]
        flat_items = list(itertools.chain.from_iterable(leaves_per_req))
        if not flat_items or any(n <= 0 for n in items_per_req):
            return None, None
        loop = asyncio.get_running_loop()
        identities = await asyncio.gather(
            *(
                loop.run_in_executor(
                    self.preprocessor.io_executor, self._image_identity, item
                )
                for item in flat_items
            )
        )
        if any(identity is None for identity in identities):
            return None, None

        merge = getattr(self.identity_processor, "spatial_merge_size", 2)
        grid_thw = torch.tensor(
            [list(grid) for _, _, grid, _ in identities], dtype=torch.long
        ).reshape(-1, 3)
        token_counts = [int(g.prod()) // (merge**2) for g in grid_thw]
        item_hashes = [int(item_hash) for _, _, _, item_hash in identities]
        target = self.model.thinker if hasattr(self.model, "thinker") else self.model
        ctx = EncodeContext(
            req_id=requests[0]["req_id"],
            modality=Modality.IMAGE,
            preprocess_result=EncoderPreprocessResult(
                mm_inputs={}, grid_thw=grid_thw, token_counts=token_counts
            ),
            get_feature_fn=target.get_image_feature,
            mm_feature=None,
            num_items=len(identities),
            items_per_req=items_per_req,
            aux_data={"item_hashes": item_hashes},
            str_mm_hashes=[self._mm_cache_key(h) for h in item_hashes],
            use_global_cache=use_global_cache and self.mm_global_cache is not None,
            is_health_check=is_health_check,
        )
        return ctx, identities

    async def _preprocess_identities(self, identities, indices) -> List:
        """Pixel preprocessing of the given images (cache misses only); each
        grid must match the header prediction the sizes were published from."""
        if not indices:
            return []
        loop = asyncio.get_running_loop()
        outputs = await asyncio.gather(
            *(
                loop.run_in_executor(
                    self.preprocessor.preproc_executor,
                    self.identity_processor.epd_preprocess_image,
                    identities[i][0],
                    identities[i][1],
                )
                for i in indices
            )
        )
        for i, (_, grid) in zip(indices, outputs):
            if grid.reshape(-1).tolist() != list(identities[i][2]):
                raise InternalError(
                    f"Image grid {grid.reshape(-1).tolist()} differs from the "
                    f"header prediction {list(identities[i][2])}"
                )
        return outputs

    def _forward_preprocessed(
        self, ctx: Optional[EncodeContext], outputs, token_counts
    ):
        """One ViT forward over preprocessed (pixel_values, grid) pairs."""
        if not outputs:
            return []
        item = MultimodalDataItem.from_dict(
            {
                "modality": Modality.IMAGE,
                "feature": _convert(torch.cat([f for f, _ in outputs], dim=0)),
            }
        )
        item.set(
            "image_grid_thw", torch.cat([g.reshape(-1, 3) for _, g in outputs], dim=0)
        )
        if ctx is not None:
            get_feature_fn = ctx.get_feature_fn
        else:
            target = (
                self.model.thinker if hasattr(self.model, "thinker") else self.model
            )
            get_feature_fn = target.get_image_feature
        forward_start = time.perf_counter()
        with self._get_model_forward_lock(), torch.inference_mode():
            embedding = get_feature_fn([item])
            embedding = embedding.reshape(-1, embedding.shape[-1])
        if encoder_metrics_collector is not None:
            encoder_metrics_collector.observe_model_forward(
                time.perf_counter() - forward_start, modality="image"
            )
        return self.slice_embedding(embedding, token_counts)

    async def _compute_identity_embedding(
        self, ctx: EncodeContext, identities, *, keep_on_gpu: bool = True
    ) -> Optional[torch.Tensor]:
        """Uncached identity-first ViT forward used by TP=1 health probes."""
        counts = ctx.preprocess_result.token_counts
        indices = list(range(len(identities)))
        vit_inputs = await self._preprocess_identities(identities, indices)
        vit_exec = getattr(self, "_vit_gpu_executor", None)
        if vit_exec is not None and vit_inputs:

            def _run_identity_vit_sync():
                dev = getattr(self, "device", None)
                if isinstance(dev, torch.device) and dev.type == "cuda":
                    torch.cuda.set_device(dev)
                return self._forward_preprocessed(ctx, vit_inputs, counts)

            vit_slices = await asyncio.get_running_loop().run_in_executor(
                vit_exec, _run_identity_vit_sync
            )
        else:
            vit_slices = self._forward_preprocessed(ctx, vit_inputs, counts)

        mm_embedding = torch.cat(vit_slices, dim=0)
        if not keep_on_gpu:
            mm_embedding = mm_embedding.cpu()
        return mm_embedding

    # ------------------------------------------------------------------
    # Lock-free pipelined cache_only path (TP=1 Mooncake pull-cache)
    # ------------------------------------------------------------------

    def _init_cache_only_pipeline(self) -> None:
        if getattr(self, "_cache_only_pipeline_ready", False):
            return
        self._l2_lookup_executor = concurrent.futures.ThreadPoolExecutor(
            max_workers=int(os.environ.get("SGLANG_ENCODER_L2_LOOKUP_WORKERS", "16")),
            thread_name_prefix="enc-l2-exist",
        )
        self._l2_put_executor = concurrent.futures.ThreadPoolExecutor(
            max_workers=int(os.environ.get("SGLANG_ENCODER_L2_PUT_WORKERS", "8")),
            thread_name_prefix="enc-l2-put",
        )
        self._vit_gpu_executor = concurrent.futures.ThreadPoolExecutor(
            max_workers=1,
            thread_name_prefix="enc-vit-gpu",
        )
        self._data_uri_id_cache: OrderedDict[bytes, Tuple[Tuple[int, ...], int]] = (
            OrderedDict()
        )
        self._data_uri_id_lock = threading.Lock()
        self._data_uri_id_cache_cap = int(
            os.environ.get("SGLANG_ENCODER_DATA_URI_ID_CACHE_SIZE", "32768")
        )
        self._max_vit_batch_images = max(
            1, int(os.environ.get("SGLANG_ENCODER_VIT_MAX_BATCH_IMAGES", "16"))
        )
        self._max_vit_batch_tokens = max(
            4096, int(os.environ.get("SGLANG_ENCODER_VIT_MAX_BATCH_TOKENS", "36864"))
        )
        self._max_cache_only_inflight = max(
            4, int(envs.SGLANG_ENCODER_CACHE_ONLY_MAX_INFLIGHT.get())
        )
        self._max_decoded_misses = max(
            self._max_vit_batch_images,
            int(os.environ.get("SGLANG_ENCODER_VIT_MAX_DECODED_MISSES", "32")),
        )
        self._inflight_miss_futs: Dict[str, asyncio.Future] = {}
        self._vit_miss_queue: Optional[asyncio.Queue] = None
        self._vit_miss_queue_loop: Optional[asyncio.AbstractEventLoop] = None
        self._cache_only_http_sem: Optional[asyncio.Semaphore] = None
        self._miss_decode_sem: Optional[asyncio.Semaphore] = None
        self._vit_worker_task: Optional[asyncio.Task] = None
        self._peeked_vit_item: Optional[Tuple] = None
        self._l2_put_tasks: Set[asyncio.Task] = set()
        if not hasattr(self, "_active_cache_only_reqs"):
            self._active_cache_only_reqs = 0
        if not hasattr(self, "_active_vit_forwards"):
            self._active_vit_forwards = 0
        self._cache_only_pipeline_ready = True

    def _ensure_vit_batch_worker(self, loop: asyncio.AbstractEventLoop) -> None:
        self._init_cache_only_pipeline()
        if (
            self._vit_miss_queue is None
            or self._vit_miss_queue_loop is not loop
            or self._vit_worker_task is None
            or self._vit_worker_task.done()
        ):
            self._vit_miss_queue = asyncio.Queue()
            self._vit_miss_queue_loop = loop
            self._cache_only_http_sem = asyncio.Semaphore(self._max_cache_only_inflight)
            self._miss_decode_sem = asyncio.Semaphore(self._max_decoded_misses)
            self._peeked_vit_item = None
            self._vit_worker_task = loop.create_task(self._vit_batch_worker_loop())

    def _identify_one_fast_sync(self, item: Any):
        digest: Optional[bytes] = None
        if (
            isinstance(item, str)
            and item.startswith("data:")
            and self._data_uri_id_cache_cap > 0
        ):
            digest = hashlib.blake2b(
                item.encode("ascii", errors="ignore"), digest_size=20
            ).digest()
            with self._data_uri_id_lock:
                hit = self._data_uri_id_cache.get(digest)
                if hit is not None:
                    self._data_uri_id_cache.move_to_end(digest)
                    return hit

        ident = self._image_identity(item)
        if ident is None:
            return None
        _, _, grid, item_hash = ident
        res = (tuple(int(x) for x in grid), int(item_hash))
        if digest is not None:
            with self._data_uri_id_lock:
                self._data_uri_id_cache[digest] = res
                self._data_uri_id_cache.move_to_end(digest)
                while len(self._data_uri_id_cache) > self._data_uri_id_cache_cap:
                    self._data_uri_id_cache.popitem(last=False)
        return res

    def _identify_chunk_fast_sync(self, items: List[Any]) -> List[Any]:
        return [self._identify_one_fast_sync(it) for it in items]

    def _preproc_miss_item_sync(self, raw_leaf: Any, expected_grid: Tuple[int, ...]):
        re_ident = self._image_identity(raw_leaf)
        if re_ident is None:
            raise BadRequestError(
                "cache_only EPD encode failed to reload image media on L2 miss"
            )
        snap, cfg, grid_re, _ = re_ident
        if tuple(int(x) for x in grid_re) != tuple(expected_grid):
            raise InternalError(
                f"Reloaded image grid {list(grid_re)} differs from header grid {list(expected_grid)}"
            )
        pixel_values, grid = self.identity_processor.epd_preprocess_image(snap, cfg)
        actual_grid = tuple(int(x) for x in grid.reshape(-1).tolist())
        if actual_grid != tuple(expected_grid):
            raise InternalError(
                f"Image grid {list(actual_grid)} differs from the header prediction {list(expected_grid)}"
            )
        return pixel_values, grid

    async def _produce_missing_l2_key(
        self,
        key: str,
        raw_leaf: Any,
        expected_grid: Tuple[int, ...],
        token_count: int,
        fut: asyncio.Future,
    ) -> None:
        loop = asyncio.get_running_loop()
        self._ensure_vit_batch_worker(loop)
        assert self._miss_decode_sem is not None
        sem = self._miss_decode_sem
        acquired = False
        enqueued = False
        try:
            await sem.acquire()
            acquired = True
            pixel_values, grid = await loop.run_in_executor(
                self.preprocessor.preproc_executor,
                self._preproc_miss_item_sync,
                raw_leaf,
                expected_grid,
            )
            del raw_leaf
            assert self._vit_miss_queue is not None
            self._vit_miss_queue.put_nowait(
                (key, pixel_values, grid, token_count, fut, sem)
            )
            enqueued = True
        except BaseException as exc:
            if acquired and not enqueued:
                sem.release()
            self._inflight_miss_futs.pop(key, None)
            err = (
                exc
                if isinstance(exc, (MMError, BadRequestError, InternalError))
                else MMError(
                    f"Preprocess failed for {key}: {exc}",
                    code=getattr(exc, "code", HTTPStatus.INTERNAL_SERVER_ERROR),
                )
            )
            if not fut.done():
                fut.set_exception(err)

    def _run_vit_and_stage_sync(self, batch: List[Tuple]):
        dev = getattr(self, "device", None)
        if isinstance(dev, torch.device) and dev.type == "cuda":
            torch.cuda.set_device(dev)
        keys = [b[0] for b in batch]
        outputs = [(b[1], b[2]) for b in batch]
        token_counts = [b[3] for b in batch]

        vit_slices = self._forward_preprocessed(None, outputs, token_counts)
        ring = getattr(self, "staging_ring", None)
        if ring is None:
            raise MMError(
                "Encoder staging_ring closed during ViT stage",
                code=HTTPStatus.SERVICE_UNAVAILABLE,
            )
        staged = ring.stage_and_prepare_put(keys, vit_slices)
        del vit_slices, outputs
        return staged

    async def _complete_l2_put_batch(
        self, staged, batch_key_futs: List[Tuple[str, asyncio.Future]]
    ) -> None:
        loop = asyncio.get_running_loop()
        ring = getattr(self, "staging_ring", None)
        try:
            if ring is None:
                stage_ok = False
            else:
                stage_ok = await loop.run_in_executor(
                    self._l2_put_executor,
                    lambda: ring.finish_staged_put(staged, skip_exist_check=True),
                )
            if not stage_ok:
                raise MMError(
                    "Failed to populate missing image embeddings into Mooncake store",
                    code=HTTPStatus.SERVICE_UNAVAILABLE,
                )
        except BaseException as exc:
            err = (
                exc
                if isinstance(exc, MMError)
                else MMError(
                    f"Mooncake L2 put failed: {exc}",
                    code=getattr(exc, "code", HTTPStatus.SERVICE_UNAVAILABLE),
                )
            )
            for key, fut in batch_key_futs:
                self._inflight_miss_futs.pop(key, None)
                if not fut.done():
                    fut.set_exception(err)
            return

        for key, fut in batch_key_futs:
            self._inflight_miss_futs.pop(key, None)
            if not fut.done():
                fut.set_result(True)

    async def _vit_batch_worker_loop(self) -> None:
        loop = asyncio.get_running_loop()
        assert self._vit_miss_queue is not None
        q = self._vit_miss_queue
        while not getattr(self, "_closed", False):
            try:
                if self._peeked_vit_item is not None:
                    first = self._peeked_vit_item
                    self._peeked_vit_item = None
                else:
                    first = await q.get()
                if first is None:
                    break
                batch = [first]
                cur_tokens = int(first[3])
                await asyncio.sleep(0)
                while len(batch) < self._max_vit_batch_images and not q.empty():
                    nxt = q.get_nowait()
                    if nxt is None:
                        q.put_nowait(None)
                        break
                    nxt_tokens = int(nxt[3])
                    if batch and (cur_tokens + nxt_tokens > self._max_vit_batch_tokens):
                        self._peeked_vit_item = nxt
                        break
                    batch.append(nxt)
                    cur_tokens += nxt_tokens

                batch_key_futs = [(b[0], b[4]) for b in batch]
                batch_sems = [b[5] for b in batch]
                self._active_vit_forwards = getattr(self, "_active_vit_forwards", 0) + 1
                try:
                    staged = await loop.run_in_executor(
                        self._vit_gpu_executor, self._run_vit_and_stage_sync, batch
                    )
                except BaseException as exc:
                    err = (
                        exc
                        if isinstance(exc, MMError)
                        else MMError(
                            f"ViT forward/stage failed: {exc}",
                            code=getattr(exc, "code", HTTPStatus.INTERNAL_SERVER_ERROR),
                        )
                    )
                    for key, fut in batch_key_futs:
                        self._inflight_miss_futs.pop(key, None)
                        if not fut.done():
                            fut.set_exception(err)
                    continue
                finally:
                    self._active_vit_forwards = max(
                        0, getattr(self, "_active_vit_forwards", 1) - 1
                    )
                    # Drop pixel_values references and release decode permits immediately
                    # after the GPU ViT forward finishes, before async L2 PUT runs.
                    batch.clear()
                    for s in batch_sems:
                        s.release()

                put_task = loop.create_task(
                    self._complete_l2_put_batch(staged, batch_key_futs)
                )
                self._l2_put_tasks.add(put_task)
                put_task.add_done_callback(self._l2_put_tasks.discard)
            except asyncio.CancelledError:
                break
            except Exception as exc:
                logger.error(
                    f"Unexpected error in _vit_batch_worker_loop: {exc}", exc_info=True
                )

    async def encode_cache_only_pipelined(
        self, request: dict, modality: Modality
    ) -> Tuple[int, int, int, Optional[str], Optional[int]]:
        """Lock-free pipelined cache_only encode for TP=1 Mooncake pull-cache.

        L2 cache-hit requests return immediately after header identification and
        batch_is_exist without entering any ViT queue; cache-miss images run
        single-flight CPU pixel preprocessing in parallel, micro-batch on a
        dedicated GPU ViT thread (never blocking the asyncio event loop), and
        overlap Mooncake L2 PUTs asynchronously across batches.
        """
        self._init_cache_only_pipeline()
        loop = asyncio.get_running_loop()
        self._ensure_vit_batch_worker(loop)
        assert self._cache_only_http_sem is not None
        http_sem = self._cache_only_http_sem
        req_id = request.get("req_id", "?")
        self._active_cache_only_reqs = getattr(self, "_active_cache_only_reqs", 0) + 1
        http_sem_held = False
        try:
            await http_sem.acquire()
            http_sem_held = True
            if modality != Modality.IMAGE or self.identity_processor is None:
                raise BadRequestError(
                    f"cache_only encode requires an image processor with epd_image_identity, got {modality}"
                )
            store = self._resolve_embedding_store()
            if getattr(self, "staging_ring", None) is None or store is None:
                raise BadRequestError(
                    "cache_only EPD encode requires --enable-mm-global-cache with a backing embedding store"
                )
            leaves = EncoderPreprocessor._flatten_nested_items(
                request.get("mm_items") or []
            )
            # Release raw mm_items reference from request dict early so hit items
            # can be garbage-collected before awaiting any miss completion.
            request["mm_items"] = None
            if not leaves:
                raise BadRequestError("missing or empty mm_items")

            if len(leaves) <= 4:
                identities = await loop.run_in_executor(
                    self.preprocessor.io_executor,
                    self._identify_chunk_fast_sync,
                    leaves,
                )
            else:
                chunks = [leaves[i : i + 4] for i in range(0, len(leaves), 4)]
                chunk_outs = await asyncio.gather(
                    *(
                        loop.run_in_executor(
                            self.preprocessor.io_executor,
                            self._identify_chunk_fast_sync,
                            ch,
                        )
                        for ch in chunks
                    )
                )
                identities = list(itertools.chain.from_iterable(chunk_outs))

            if any(ident is None for ident in identities):
                raise BadRequestError(
                    "cache_only EPD encode could not identify all images from headers"
                )

            merge = int(getattr(self.identity_processor, "spatial_merge_size", 2))
            merge_sq = merge * merge
            grid_list = [list(g) for g, _ in identities]
            grid_tuples = [g for g, _ in identities]
            token_counts = [
                (int(g[0]) * int(g[1]) * int(g[2])) // merge_sq for g in grid_list
            ]
            item_hashes = [int(ih) for _, ih in identities]
            del identities
            keys = [self._mm_cache_key(h) for h in item_hashes]

            first_index: Dict[str, int] = {}
            for i, key in enumerate(keys):
                if key not in first_index:
                    first_index[key] = i
            unique_keys = list(first_index.keys())

            try:
                store_mask = await loop.run_in_executor(
                    self._l2_lookup_executor,
                    store.batch_is_exist,
                    unique_keys,
                )
            except Exception as e:
                logger.warning(
                    f"[{req_id}] Mooncake batch_is_exist failed ({e!r}); treating all as misses"
                )
                store_mask = [False] * len(unique_keys)

            store_misses = [k for k, ok in zip(unique_keys, store_mask) if not ok]
            unhit_keys = set(store_misses)
            unhit_count = sum(1 for k in keys if k in unhit_keys)
            if encoder_metrics_collector is not None and not is_health_check_request(
                req_id
            ):
                encoder_metrics_collector.record_cache_files(
                    max(len(keys) - unhit_count, 0),
                    len(keys),
                    modality="image",
                )

            # Release fast-lane lookup gate immediately after batch_is_exist and
            # register all single-flight miss futures synchronously in one pass.
            http_sem.release()
            http_sem_held = False

            wait_futs: List[asyncio.Future] = []
            for k in store_misses:
                existing_fut = self._inflight_miss_futs.get(k)
                if existing_fut is not None and not existing_fut.done():
                    wait_futs.append(asyncio.shield(existing_fut))
                    continue
                fut = loop.create_future()
                fut.add_done_callback(
                    lambda f: f.exception() if not f.cancelled() else None
                )
                self._inflight_miss_futs[k] = fut
                idx = first_index[k]
                raw_leaf = leaves[idx]
                loop.create_task(
                    self._produce_missing_l2_key(
                        k,
                        raw_leaf,
                        grid_tuples[idx],
                        token_counts[idx],
                        fut,
                    )
                )
                wait_futs.append(asyncio.shield(fut))
            del leaves

            if wait_futs:
                await asyncio.gather(*wait_futs)

            await self._maybe_step_profiler(1)

            num_tokens = sum(token_counts)
            embedding_dim = self._embedding_dims[Modality.IMAGE]
            nbytes = num_tokens * embedding_dim * self._element_size
            request["grid_dim"] = grid_list
            request["item_hashes_hex"] = [f"{int(h):x}" for h in item_hashes]
            request["cache_namespace"] = self._mm_cache_namespace
            request["mooncake_store_config"] = self.export_mooncake_store_config()
            return (nbytes, num_tokens, embedding_dim, None, None)
        except Exception as e:
            error_code = int(getattr(e, "code", HTTPStatus.INTERNAL_SERVER_ERROR))
            logger.error(
                f"encode_cache_only_pipelined failed for {req_id}: {e}", exc_info=True
            )
            return (0, 0, 0, str(e), error_code)
        finally:
            self._active_cache_only_reqs = max(
                0, getattr(self, "_active_cache_only_reqs", 1) - 1
            )
            if http_sem_held:
                http_sem.release()

    async def encode(
        self, mm_items, modality: Modality, req_id, num_parts, part_idx, hashes=None
    ):
        """Encode one request: the batch-of-1 case of batch_encode."""
        results = await self.batch_encode(
            [
                {
                    "req_id": req_id,
                    "num_parts": num_parts,
                    "part_idx": part_idx,
                    "mm_items": mm_items,
                    "hashes": hashes,
                }
            ],
            modality,
        )
        return results[0]

    async def encode_request(self, req: dict, modality: Modality):
        """Adapt a request dictionary to the single-request encode interface."""
        return await self.encode(
            mm_items=req["mm_items"],
            modality=modality,
            req_id=req["req_id"],
            num_parts=req["num_parts"],
            part_idx=req["part_idx"],
            hashes=req.get("hashes"),
        )

    # For zmq_to_tokenizer zmq_to_scheduler and mooncake
    async def send(
        self, req_id, prefill_host, embedding_port, session_id=None, buffer_address=None
    ):
        state = self.req_states.get(req_id)
        if state is None:
            # False = nothing transferred: callers must not count this send
            # nor report success, or the decoder waits on an ack never coming.
            logger.warning(
                f"MMEncoder.send: no embedding for req_id={req_id} "
                f"(already released or unknown)"
            )
            return False
        await self.send_to_destination(
            state,
            SendDestination.from_host_port(
                prefill_host,
                embedding_port,
                session_id=session_id,
                buffer_address=buffer_address,
            ),
        )
        return True

    # For zmq_to_scheduler
    async def send_with_url(
        self,
        req_id,
    ):
        state = self.req_states.get(req_id)
        if state is None:
            return
        sent_urls: Set[str] = set()
        all_tasks: List[Tuple[asyncio.Task, str]] = []
        start_time = asyncio.get_running_loop().time()
        timeout = self.send_timeout
        cond = await _get_receive_condition(req_id)
        failure: Optional[str] = None
        failure_code = HTTPStatus.BAD_GATEWAY

        try:
            while True:
                if state.release_requested:
                    # An upstream abort, not a delivery failure.
                    break

                async with rid_lock:
                    current_targets = rid_to_receive_endpoint.get(req_id, set()).copy()
                    expected_count = rid_to_receive_count.get(req_id)

                new_targets = current_targets - sent_urls

                if new_targets:
                    logger.info(
                        f"Found {len(new_targets)} new endpoints for {req_id}. Starting tasks..."
                    )
                    for url in new_targets:
                        task = asyncio.create_task(
                            self.send_to_destination(
                                state,
                                SendDestination.from_url(url),
                            )
                        )
                        all_tasks.append((task, url))
                        sent_urls.add(url)  # Mark as handled immediately
                if expected_count is not None and len(sent_urls) >= expected_count:
                    logger.info(
                        f"All {expected_count} endpoints initiated for {req_id}. Breaking loop."
                    )
                    break
                remaining = timeout - (asyncio.get_running_loop().time() - start_time)
                if remaining <= 0:
                    failure = (
                        f"timed out after {timeout}s with "
                        f"{len(sent_urls)}/{expected_count} destination(s) initiated"
                    )
                    failure_code = HTTPStatus.GATEWAY_TIMEOUT
                    break

                async with cond:
                    try:
                        await asyncio.wait_for(cond.wait(), timeout=remaining)
                    except asyncio.TimeoutError:
                        continue

            if all_tasks:
                logger.info(
                    f"Loop finished. Awaiting completion of {len(all_tasks)} sending tasks..."
                )
                tasks_only = [t[0] for t in all_tasks]
                results = await asyncio.gather(*tasks_only, return_exceptions=True)

                failed = []
                for i, result in enumerate(results):
                    url = all_tasks[i][1]  # Retrieve URL associated with the task
                    # A cancelled send delivered nothing, and CancelledError
                    # is not an Exception; outer cancellation re-raises out of
                    # gather rather than landing here.
                    if isinstance(result, BaseException):
                        logger.error(f"Failed to send to {url}: {result!r}")
                        failed.append(url)
                    else:
                        logger.debug(f"Successfully sent to {url}")
                if failed and failure is None:
                    failure = f"delivery failed for {failed}"

            if failure is not None:
                raise MMError(
                    f"[{req_id}] embedding delivery failed: {failure}",
                    code=failure_code,
                )

            logger.info(f"All tasks completed for req_id: {req_id}")

        finally:
            logger.info(f"Cleaning up resources for req_id {req_id}")
            await self.release_request(req_id)

    def _get_profiler_executor(self) -> concurrent.futures.ThreadPoolExecutor:
        executor = getattr(self, "_profiler_executor", None)
        if executor is None:
            executor = concurrent.futures.ThreadPoolExecutor(
                max_workers=1,
                thread_name_prefix="enc-profiler",
            )
            self._profiler_executor = executor
        return executor

    def _step_profiler_sync(self, steps: int = 1) -> None:
        profiler = self.profiler
        if profiler is None or not getattr(profiler, "is_active", True):
            return
        with self._get_model_forward_lock():
            for _ in range(steps):
                if not getattr(profiler, "is_active", True):
                    break
                profiler.step()

    async def _maybe_step_profiler(self, steps: int = 1) -> None:
        profiler = getattr(self, "profiler", None)
        if profiler is None or not getattr(profiler, "is_active", True):
            return
        loop = asyncio.get_running_loop()
        await loop.run_in_executor(
            self._get_profiler_executor(), self._step_profiler_sync, steps
        )

    async def start_profiler_async(
        self, req: ProfileReq, *, rank: Optional[int] = None
    ) -> Tuple[bool, Optional[str]]:
        if self.profiler is None:
            self.profiler = EncoderProfiler(self.rank if rank is None else rank)
        loop = asyncio.get_running_loop()

        def _start() -> Tuple[bool, Optional[str]]:
            with self._get_model_forward_lock():
                return self.profiler.start(req)

        return await loop.run_in_executor(self._get_profiler_executor(), _start)

    async def stop_profiler_async(self) -> Tuple[bool, Optional[str]]:
        if self.profiler is None:
            return False, "profiling not initialized"
        loop = asyncio.get_running_loop()

        def _stop() -> Tuple[bool, Optional[str]]:
            with self._get_model_forward_lock():
                return self.profiler.stop()

        return await loop.run_in_executor(self._get_profiler_executor(), _stop)


class EncoderProfiler:
    def __init__(self, rank: int):
        self.rank = rank
        self.profiler = None
        self.steps_left = None
        self.output_dir = None
        self.prefix = None
        self.profile_id = None
        self._lock = threading.Lock()

    @property
    def is_active(self) -> bool:
        return self.profiler is not None

    def start(self, obj: ProfileReq):
        with self._lock:
            if self.profiler is not None:
                return False, "profiling already running"

            output_dir = obj.output_dir or os.getenv(
                "SGLANG_TORCH_PROFILER_DIR", "/tmp"
            )
            os.makedirs(output_dir, exist_ok=True)
            self.output_dir = output_dir
            self.prefix = obj.profile_prefix or "encoder"
            self.profile_id = str(time.time())

            activities = obj.activities or ["CPU", "GPU"]
            torch_activities = []
            if "CPU" in activities:
                torch_activities.append(torch.profiler.ProfilerActivity.CPU)
            if "GPU" in activities:
                torch_activities.append(torch.profiler.ProfilerActivity.CUDA)

            profile_memory = "MEM" in activities
            if not torch_activities and not profile_memory:
                return False, "no supported activities"

            self.profiler = torch.profiler.profile(
                activities=torch_activities,
                with_stack=True if obj.with_stack is None else obj.with_stack,
                record_shapes=False if obj.record_shapes is None else obj.record_shapes,
                profile_memory=profile_memory,
            )
            self.profiler.start()
            self.steps_left = obj.num_steps
            logger.info(
                f"Encoder profiling started. output_dir={self.output_dir} profile_id={self.profile_id}"
            )
            return True, None

    def _stop_locked(self):
        if self.profiler is None:
            return False, "profiling not running"
        self.profiler.stop()
        filename = f"{self.prefix}-rank{self.rank}-{self.profile_id}.trace.json"
        trace_path = os.path.join(self.output_dir, filename)
        self.profiler.export_chrome_trace(trace_path)
        logger.info("Encoder profiling saved to: %s", trace_path)
        self.profiler = None
        self.steps_left = None
        return True, None

    def step(self):
        with self._lock:
            if self.profiler is None:
                return
            self.profiler.step()
            if self.steps_left is not None:
                self.steps_left -= 1
                if self.steps_left <= 0:
                    self._stop_locked()

    def stop(self):
        with self._lock:
            return self._stop_locked()


async def run_encoder(
    server_args: ServerArgs, schedule_path, dist_init_method, rank: int
):
    encoder = MMEncoder(server_args, schedule_path, dist_init_method, rank)
    while True:
        request = await async_sock_recv(encoder.schedule_socket)
        await _handle_encoder_worker_request(encoder, request)


async def _handle_encoder_worker_request(encoder: MMEncoder, request):
    if isinstance(request, ProfileReq):
        if request.req_type == ProfileReqType.START_PROFILE:
            await encoder.start_profiler_async(request)
        else:
            await encoder.stop_profiler_async()
    elif isinstance(request, dict) and request.get("type") == "batch_encode":
        await encoder.batch_encode(
            request["requests"],
            Modality.from_str(request["modality"]),
        )
    else:
        # Health-check rids need no special routing: batch_encode derives
        # health semantics from the rid prefix itself.
        await encoder.encode_request(request, Modality.from_str(request["modality"]))


def launch_encoder(server_args, schedule_path, dist_init_method, rank):
    publish(server_args, role="encoder")
    try:
        asyncio.run(run_encoder(server_args, schedule_path, dist_init_method, rank))
    except KeyboardInterrupt:
        logger.info(f"Exit rank {rank}")
    except Exception:
        traceback.print_exc()


# Per-process encoder metrics collector. Set by
# runtime.launch_local_runtime (non-DP) and
# runtime.run_dp_worker (DP mode). None when metrics disabled. Kept
# here because MMEncoder GPU methods reference it directly.
encoder_metrics_collector: Optional[EncoderMetricsCollector] = None
