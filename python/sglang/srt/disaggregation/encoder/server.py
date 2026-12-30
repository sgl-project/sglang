import asyncio
import concurrent.futures
import contextlib
import ctypes
import hashlib
import logging
import os
import signal
import threading
import time
import traceback
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from http import HTTPStatus
from typing import (
    TYPE_CHECKING,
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
from sglang.srt.disaggregation.encoder.effective_mode import (
    is_encoder_pull_cache_enabled,
    validate_active_pull_cache_encoder_mm_store,
)
from sglang.srt.disaggregation.encoder.preprocessor import (
    EncoderPreprocessor,
    EncoderPreprocessResult,
    _convert,
    _mm_grid_attrs,
)
from sglang.srt.disaggregation.encoder.receiver import (
    EmbeddingData,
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

if TYPE_CHECKING:
    from sglang.srt.disaggregation.encoder.gpu_staging_ring import EncoderGpuStagingRing
    from sglang.srt.disaggregation.encoder.pull_pipeline import (
        MooncakePullCachePipeline,
    )


class _WeightGeneration(msgspec.Struct):
    weight_version: str
    cache_namespace: str
    inflight: int = 0
    draining: bool = False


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


class MMEncoder:
    # Class defaults keep lightweight unit-test encoders on the generic path.
    server_args: Optional[ServerArgs] = None
    identity_processor = None
    _identity_processor_checked: bool = False
    model_config: Optional[ModelConfig] = None
    cache_namespace: str = "default"
    _mm_cache_model_id: str = "default"
    _mm_cache_namespace: str = "default"
    weight_version: str = "default"
    _inflight_sem: Optional[asyncio.Semaphore] = None
    _admitted: Optional[Set[str]] = None
    use_pull_cache: bool = False
    pull_pipeline: Optional["MooncakePullCachePipeline"] = None
    _embedding_store: Any = None
    _staging_ring: Optional["EncoderGpuStagingRing"] = None
    mm_global_cache: Any = None
    mm_global_cache_enabled: Optional[bool] = None
    _global_cache_enabled: Optional[bool] = None
    mm_cache: Any = None
    context: Any = None
    sync_context: Any = None
    executor: Optional[concurrent.futures.ThreadPoolExecutor] = None
    profiler: Any = None
    _profiler_executor: Optional[concurrent.futures.ThreadPoolExecutor] = None
    schedule_socket: Any = None
    scheduler_send_sockets: Optional[dict] = None
    scheduler_send_locks: Optional[dict] = None
    req_states: Optional[Dict[str, ReqState]] = None
    background_tasks: Optional[Set[asyncio.Task]] = None
    tp_size: Optional[int] = None
    gpu_id: int = 0
    rank: int = 0
    dp_rank: int = 0
    use_mooncake: bool = False
    transfer_backend: Optional[str] = None
    delivery: Optional[EncoderDelivery] = None
    engine: Any = None
    local_ip: Optional[str] = None
    _weight_gen_lock: Optional[threading.Lock] = None
    _active_weight_gen: Optional[_WeightGeneration] = None
    _pending_weight_rotations: int = 0
    _weight_gen_waiters: Optional[
        List[Tuple[asyncio.AbstractEventLoop, asyncio.Event]]
    ] = None
    _closed: bool = False

    _MODEL_FORWARD_LOCK_GUARD = threading.Lock()
    _model_forward_lock: Optional[threading.Lock] = None
    _WEIGHT_GEN_LOCK_GUARD = threading.Lock()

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
        self.dp_rank = 0
        self._model_forward_lock = threading.Lock()
        self._weight_gen_lock = threading.Lock()
        self._weight_gen_waiters = []
        self._pending_weight_rotations = 0
        self.profiler = EncoderProfiler(rank)
        self._profiler_executor = None
        self._closed = False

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
        self._mm_cache_model_id = f"{get_model().model_path}@{get_model().revision}"
        self.update_weight_version(get_serving().weight_version)

        self.scheduler_send_sockets = {}
        self.scheduler_send_locks = {}
        self.executor = concurrent.futures.ThreadPoolExecutor(max_workers=10)

        embedding_cache_size = int(os.environ.get("SGLANG_VLM_CACHE_SIZE_MB", "4096"))
        self.mm_cache = MultiModalStaticCache(embedding_cache_size * 1024 * 1024)
        self.mm_cache_lock = asyncio.Lock()

        self.send_timeout = envs.SGLANG_ENCODER_SEND_TIMEOUT.get()
        self.background_tasks: Set[asyncio.Task] = set()

        # Embedding dtype = model param dtype. Always available (both transfer
        # backends and the global-cache pool rely on it).
        self._embedding_dtype = next(self.model.parameters()).dtype
        self._element_size = torch.tensor(
            [], dtype=self._embedding_dtype
        ).element_size()
        self._embedding_dims = self._infer_embedding_dims()

        self._init_global_cache(server_args)

        if self.use_pull_cache:
            self.context = None
            self.sync_context = None
        else:
            self.context = zmq.asyncio.Context(2)
            self.sync_context = zmq.Context()  # Reuse sync context for thread pool

        if schedule_path is not None:
            if self.context is None:
                self.context = zmq.asyncio.Context(1)
            self.schedule_socket = get_zmq_socket(
                self.context, zmq.PULL, schedule_path, True
            )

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

    @property
    def embedding_store(self) -> Any:
        if (
            self.pull_pipeline is not None
            and self.pull_pipeline.embedding_store is not None
        ):
            return self.pull_pipeline.embedding_store
        return self._embedding_store

    @embedding_store.setter
    def embedding_store(self, value: Any) -> None:
        self._embedding_store = value

    @property
    def staging_ring(self) -> Optional["EncoderGpuStagingRing"]:
        if self.pull_pipeline is not None:
            return self.pull_pipeline.staging_ring
        return self._staging_ring

    @staging_ring.setter
    def staging_ring(self, value: Optional["EncoderGpuStagingRing"]) -> None:
        self._staging_ring = value

    def _get_model_forward_lock(self) -> threading.Lock:
        lock = self._model_forward_lock
        if lock is None:
            with self._MODEL_FORWARD_LOCK_GUARD:
                lock = self._model_forward_lock
                if lock is None:
                    lock = threading.Lock()
                    self._model_forward_lock = lock
        return lock

    def _get_weight_gen_lock(self) -> threading.Lock:
        lock = self._weight_gen_lock
        if lock is None:
            with self._WEIGHT_GEN_LOCK_GUARD:
                lock = self._weight_gen_lock
                if lock is None:
                    lock = threading.Lock()
                    self._weight_gen_lock = lock
        return lock

    def _compute_mm_cache_namespace(self, weight_version: str) -> str:
        return hashlib.sha1(
            f"{self._mm_cache_model_id}|{weight_version}".encode()
        ).hexdigest()[:16]

    def _ensure_active_weight_gen_locked(self) -> _WeightGeneration:
        gen = self._active_weight_gen
        if gen is None:
            wv = str(self.weight_version or "default")
            ns = (
                self._mm_cache_namespace
                if self._mm_cache_namespace != "default" or wv == "default"
                else self._compute_mm_cache_namespace(wv)
            )
            if ns == "default" and self._mm_cache_model_id != "default":
                ns = self._compute_mm_cache_namespace(wv)
                self._mm_cache_namespace = ns
            gen = _WeightGeneration(weight_version=wv, cache_namespace=ns)
            self._active_weight_gen = gen
        return gen

    def _notify_weight_gen_waiters_locked(self) -> None:
        waiters = self._weight_gen_waiters
        if not waiters:
            return
        self._weight_gen_waiters = []
        for waiter_loop, waiter_ev in waiters:
            try:
                waiter_loop.call_soon_threadsafe(waiter_ev.set)
            except RuntimeError:
                pass

    def _register_weight_gen_waiter_locked(
        self, loop: asyncio.AbstractEventLoop
    ) -> asyncio.Event:
        ev = asyncio.Event()
        if self._weight_gen_waiters is None:
            self._weight_gen_waiters = []
        self._weight_gen_waiters.append((loop, ev))
        return ev

    async def _acquire_encode_generation_async(self) -> _WeightGeneration:
        loop = asyncio.get_running_loop()
        gen_lock = self._get_weight_gen_lock()
        while True:
            with gen_lock:
                gen = self._ensure_active_weight_gen_locked()
                if self._pending_weight_rotations == 0 and not gen.draining:
                    gen.inflight += 1
                    return gen
                wait_ev = self._register_weight_gen_waiter_locked(loop)
            await wait_ev.wait()

    def _retain_encode_generation(self, gen: Optional[_WeightGeneration]) -> None:
        if gen is None:
            return
        with self._get_weight_gen_lock():
            gen.inflight += 1

    def _release_encode_generation(self, gen: Optional[_WeightGeneration]) -> None:
        if gen is None:
            return
        with self._get_weight_gen_lock():
            gen.inflight = max(0, gen.inflight - 1)
            if gen.inflight == 0:
                self._notify_weight_gen_waiters_locked()

    def _mm_cache_key(self, item_hash: Any) -> str:
        """Embedding-cache key scoped by model and weight-version namespace."""
        return f"{self._mm_cache_namespace}:{item_hash}"

    def mm_cache_key(self, item_hash: Any) -> str:
        """Embedding-cache key scoped by model and weight-version namespace."""
        return self._mm_cache_key(item_hash)

    @property
    def mm_cache_namespace(self) -> str:
        return self._mm_cache_namespace

    def embedding_dim(self, modality: Modality) -> int:
        return int(self._embedding_dims[modality])

    @property
    def embedding_dtype(self) -> Optional[torch.dtype]:
        return self._embedding_dtype

    @property
    def element_size(self) -> int:
        return int(self._element_size or 0)

    @property
    def req_timeout_s(self) -> float:
        return float(ENCODER_REQ_TIMEOUT)

    @property
    def model_forward_lock(self) -> threading.Lock:
        return self._get_model_forward_lock()

    def record_cache_files(
        self, hits: int, total: int, *, modality: str = "image"
    ) -> None:
        if encoder_metrics_collector is not None:
            encoder_metrics_collector.record_cache_files(hits, total, modality=modality)

    def record_model_forward(
        self, duration_s: float, *, modality: str = "image"
    ) -> None:
        if encoder_metrics_collector is not None:
            encoder_metrics_collector.observe_model_forward(
                duration_s, modality=modality
            )

    async def step_profiler(self, steps: int = 1) -> None:
        await self._maybe_step_profiler(steps)

    async def run_on_vit_thread(self, fn, *args):
        if self.pull_pipeline is not None:
            return await self.pull_pipeline.run_on_vit_thread(fn, *args)
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(self._get_profiler_executor(), fn, *args)

    def update_weight_version(self, weight_version: Any) -> None:
        new_wv = str(weight_version)
        new_ns = self._compute_mm_cache_namespace(new_wv)
        with self._get_weight_gen_lock():
            self.weight_version = new_wv
            self._mm_cache_namespace = new_ns
            self._active_weight_gen = _WeightGeneration(
                weight_version=new_wv,
                cache_namespace=new_ns,
            )
            self._notify_weight_gen_waiters_locked()
        logger.info(
            "Embedding cache namespace %s (weight_version=%s)",
            new_ns,
            new_wv,
        )

    async def update_weight_version_async(self, weight_version: Any) -> None:
        """Fence new encodes, drain in-flight encodes of the current generation,
        and switch to the new weight_version / cache_namespace atomically."""
        loop = asyncio.get_running_loop()
        new_wv = str(weight_version)
        new_ns = self._compute_mm_cache_namespace(new_wv)
        gen_lock = self._get_weight_gen_lock()

        with gen_lock:
            self._pending_weight_rotations += 1
            old_gen = self._ensure_active_weight_gen_locked()
            old_gen.draining = True

        try:
            while True:
                with gen_lock:
                    cur_gen = self._ensure_active_weight_gen_locked()
                    if cur_gen.inflight == 0:
                        self.weight_version = new_wv
                        self._mm_cache_namespace = new_ns
                        self._active_weight_gen = _WeightGeneration(
                            weight_version=new_wv,
                            cache_namespace=new_ns,
                        )
                        break
                    wait_ev = self._register_weight_gen_waiter_locked(loop)
                await wait_ev.wait()
        finally:
            with gen_lock:
                self._pending_weight_rotations = max(
                    0, self._pending_weight_rotations - 1
                )
                if self._pending_weight_rotations == 0:
                    active_gen = self._ensure_active_weight_gen_locked()
                    active_gen.draining = False
                self._notify_weight_gen_waiters_locked()

        logger.info(
            "Embedding cache namespace %s (weight_version=%s)",
            new_ns,
            new_wv,
        )

    def _ensure_mooncake_engine(self):
        if self.engine is not None:
            return self.engine
        engine = get_mooncake_transfer_engine()
        if engine is None:
            from sglang.srt.distributed.device_communicators.mooncake_transfer_engine import (
                init_mooncake_transfer_engine,
            )

            local_ip = self.local_ip or get_local_ip_auto()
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
        """Bound in-flight non-cache_only requests held by this encoder."""
        self._inflight_sem = asyncio.Semaphore(max(1, int(max_inflight)))
        self._admitted = set()

    async def admit_request(self, req_id: str, timeout: float) -> None:
        """Wait for an admission slot; raises MMError(503) on timeout."""
        if self._inflight_sem is None or (
            self._admitted is not None and req_id in self._admitted
        ):
            return
        try:
            await asyncio.wait_for(self._inflight_sem.acquire(), timeout=timeout)
        except asyncio.TimeoutError as exc:
            raise MMError(
                f"encoder busy: no admission slot within {timeout:.0f}s",
                code=HTTPStatus.SERVICE_UNAVAILABLE,
            ) from exc
        if self._admitted is not None:
            self._admitted.add(req_id)

    def _release_admission(self, req_id: str) -> None:
        if (
            self._admitted is not None
            and self._inflight_sem is not None
            and req_id in self._admitted
        ):
            self._admitted.discard(req_id)
            self._inflight_sem.release()

    def _init_global_cache(self, server_args: Optional[ServerArgs] = None) -> None:
        if server_args is None:
            server_args = self.server_args
        mm_cfg = get_mm()
        self.mm_global_cache_enabled = mm_cfg.enable_mm_global_cache
        self.pull_pipeline = None
        self._embedding_store = None
        self._staging_ring = None
        self.mm_global_cache = None
        self.global_cache_tp_group = None
        self.use_pull_cache = False
        self._global_cache_enabled = False

        tp_size = self.tp_size if self.tp_size is not None else get_parallel().tp_size
        eff_backend = (
            "mooncake"
            if bool(self.use_mooncake or self.transfer_backend == "mooncake")
            else self.transfer_backend
        )
        pull_requested = is_encoder_pull_cache_enabled(
            encoder_only=True,
            encoder_transfer_backend=eff_backend,
        )
        if pull_requested:
            validate_active_pull_cache_encoder_mm_store(
                server_args if server_args is not None else mm_cfg,
                enable_mm_global_cache=self.mm_global_cache_enabled,
                mm_global_cache_backend=mm_cfg.mm_global_cache_backend,
            )
            if tp_size != 1:
                raise ValueError(
                    "Active Mooncake pull-cache encoder requires --tp-size 1; "
                    f"got tp_size={tp_size}. Use --dp-size > 1 for multi-GPU encoders."
                )
            if self.rank == 0:
                from sglang.srt.disaggregation.encoder.pull_pipeline import (
                    MooncakePullCachePipeline,
                    build_identity_processor,
                )

                identity_proc = self.identity_processor
                if identity_proc is None and self.model_config is not None:
                    identity_proc = build_identity_processor(
                        server_args, self.model_config
                    )
                    self.identity_processor = identity_proc
                    self._identity_processor_checked = True

                if identity_proc is not None or (
                    self.model_config is None and not self._identity_processor_checked
                ):
                    self.pull_pipeline = MooncakePullCachePipeline.from_encoder(
                        self,
                        server_args,
                        identity_processor=identity_proc,
                    )
                    self.use_pull_cache = True
                    return

        self._global_cache_enabled = bool(self.mm_global_cache_enabled)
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

        from sglang.srt.mem_cache.embedding_cache_controller import (
            EmbeddingCacheController,
        )
        from sglang.srt.mem_cache.embedding_store import EmbeddingStoreFactory
        from sglang.srt.mem_cache.storage.mooncake_store.mm_cache_config import (
            has_explicit_mm_mooncake_master,
            resolve_mm_global_cache_store_kwargs,
        )

        backend_name = mm_cfg.mm_global_cache_backend
        backend_kwargs: Dict[str, Any] = {}
        if backend_name == "mooncake" and server_args is not None:
            backend_kwargs = resolve_mm_global_cache_store_kwargs(
                server_args,
                gpu_id=self.gpu_id,
                zero_global_segment=has_explicit_mm_mooncake_master(server_args),
            )
        embedding_store = EmbeddingStoreFactory.create_backend(
            backend_name,
            **backend_kwargs,
        )
        self._embedding_store = embedding_store
        try:
            self.mm_global_cache = EmbeddingCacheController(
                embedding_store=embedding_store,
                hidden_dims=self._embedding_dims,
                all_rank_get=False,
                dtype=self._embedding_dtype,
            )
        except BaseException:
            self._embedding_store = None
            if hasattr(embedding_store, "close"):
                embedding_store.close()
            raise

    def export_mooncake_store_config(self) -> Optional[dict]:
        if self.pull_pipeline is not None:
            return self.pull_pipeline.export_store_config()
        if self.mm_global_cache is not None:
            store = self.mm_global_cache.embedding_store
            if store is not None and hasattr(store, "export_client_config"):
                return store.export_client_config()
        store = self._embedding_store
        if store is not None and hasattr(store, "export_client_config"):
            return store.export_client_config()
        return None

    def close(self) -> bool:
        """Release caches, pull pipeline, background tasks, thread pools, and sockets.

        Returns True iff every RDMA/cache teardown step succeeded; retains live
        owning objects whenever teardown cannot complete safely to prevent UAF.
        """
        if self._closed:
            return True
        if self.background_tasks:
            for task in list(self.background_tasks):
                if not task.done():
                    task.cancel()
        if self._profiler_executor is not None:
            self._profiler_executor.shutdown(wait=False, cancel_futures=True)
            self._profiler_executor = None

        pipeline_ok = True
        if self.pull_pipeline is not None:
            try:
                res = self.pull_pipeline.close()
                pipeline_ok = res is not False
            except Exception:
                pipeline_ok = False
                logger.warning(
                    "Failed to close encoder pull_pipeline during close()",
                    exc_info=True,
                )
            if pipeline_ok:
                self.pull_pipeline = None
                self._staging_ring = None

        self.use_pull_cache = False
        self._global_cache_enabled = False

        cache_ok = True
        if self.mm_global_cache is not None:
            try:
                res = self.mm_global_cache.close()
                cache_ok = res is not False
            except Exception:
                cache_ok = False
                logger.warning("Failed to close encoder mm_global_cache", exc_info=True)
            if cache_ok:
                self.mm_global_cache = None
                self._embedding_store = None
        elif self._embedding_store is not None:
            store = self._embedding_store
            if hasattr(store, "close"):
                try:
                    res = store.close()
                    cache_ok = res is not False
                except Exception:
                    cache_ok = False
                    logger.warning(
                        "Failed to close encoder embedding_store during close()",
                        exc_info=True,
                    )
            if cache_ok:
                self._embedding_store = None

        if self.mm_cache is not None and hasattr(self.mm_cache, "clear"):
            self.mm_cache.clear()
        if self.executor is not None:
            self.executor.shutdown(wait=False, cancel_futures=True)
        if self.scheduler_send_sockets:
            for sock in list(self.scheduler_send_sockets.values()):
                with contextlib.suppress(Exception):
                    sock.close(linger=0)
            self.scheduler_send_sockets.clear()
        if self.schedule_socket is not None:
            with contextlib.suppress(Exception):
                self.schedule_socket.close(linger=0)
            self.schedule_socket = None
        if self.context is not None:
            with contextlib.suppress(Exception):
                self.context.destroy(linger=0)
            self.context = None
        if self.sync_context is not None:
            with contextlib.suppress(Exception):
                self.sync_context.destroy(linger=0)
            self.sync_context = None

        all_ok = pipeline_ok and cache_ok
        if all_ok:
            self._closed = True
        return all_ok

    def __del__(self) -> None:
        if self.context is not None:
            with contextlib.suppress(Exception):
                self.context.destroy(linger=0)
            self.context = None
        if self.sync_context is not None:
            with contextlib.suppress(Exception):
                self.sync_context.destroy(linger=0)
            self.sync_context = None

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

    def has_pending_embeddings(
        self, *, max_vit_stall_s: Optional[float] = None
    ) -> bool:
        if (
            max_vit_stall_s is not None
            and self.pull_pipeline is not None
            and self.pull_pipeline.is_vit_stalled(max_vit_stall_s)
        ):
            return False
        if self.req_states:
            return True
        if self.pull_pipeline is not None and self.pull_pipeline.is_busy():
            return True
        return False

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

    def _broadcast_global_cache_mask(self, mask: List[bool]) -> List[bool]:
        tp_size = self.tp_size if self.tp_size is not None else get_parallel().tp_size
        if tp_size > 1:
            mask_box: List[Optional[List[bool]]] = [
                [bool(x) for x in mask] if self.rank == 0 else None
            ]
            torch.distributed.broadcast_object_list(
                mask_box,
                src=0,
                group=self.global_cache_tp_group,
            )
            assert mask_box[0] is not None
            return [bool(x) for x in mask_box[0]]
        return [bool(x) for x in mask]

    async def _lookup_global_cache(
        self,
        ctx: EncodeContext,
    ) -> Tuple[List[int], List[int]]:
        if self.rank == 0:
            try:
                exist_mask = [
                    bool(e)
                    for e in await self.mm_global_cache.batch_is_exist(
                        ctx.str_mm_hashes
                    )
                ]
            except Exception:
                logger.exception(
                    "Global multimodal cache lookup failed for req %s; "
                    "falling back to ViT",
                    ctx.req_id,
                )
                exist_mask = [False] * ctx.num_items
        else:
            exist_mask = [False] * ctx.num_items

        exist_mask = self._broadcast_global_cache_mask(exist_mask)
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
        fallback_mask = [False] * ctx.num_items
        if self.rank == 0 and hit_indices:
            if prefetch_failed:
                for idx in hit_indices:
                    fallback_mask[idx] = True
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
                            fallback_mask[idx] = True
                    num_partial_fail = sum(1 for x in fallback_mask if x)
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
                        fallback_mask[idx] = True

        fallback_mask = self._broadcast_global_cache_mask(fallback_mask)
        return [i for i, is_fb in enumerate(fallback_mask) if is_fb]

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
                forward_start = time.perf_counter()
                with self._get_model_forward_lock(), torch.inference_mode():
                    mm_embedding = ctx.get_feature_fn(mm_items)
                    if not keep_on_gpu:
                        mm_embedding = mm_embedding.cpu()
                if len(mm_embedding.shape) != 2:
                    mm_embedding = mm_embedding.reshape(-1, mm_embedding.shape[-1])
                if encoder_metrics_collector is not None and not ctx.is_health_check:
                    encoder_metrics_collector.observe_model_forward(
                        time.perf_counter() - forward_start, modality=modality_str
                    )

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
                if ctx.aux_data.get("original_image_sizes") is not None:
                    req_aux_data["original_image_sizes"] = ctx.aux_data[
                        "original_image_sizes"
                    ][item_offset:item_end]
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
        is_health_check = all(
            is_health_check_request(req["req_id"]) for req in requests
        )
        if (
            is_health_check
            and self.pull_pipeline is not None
            and self.pull_pipeline.can_health_probe(modality)
        ):
            return [
                await self.pull_pipeline.health_probe(req["mm_items"], modality)
                for req in requests
            ]

        states = [self._acquire_encode_ref(req["req_id"]) for req in requests]
        use_mooncake = bool(self.use_mooncake or self.transfer_backend == "mooncake")
        keep_on_gpu = use_mooncake and not is_health_check
        # Keep use_global_cache identical across all TP ranks even though
        # self.mm_global_cache is only instantiated on rank 0.
        global_cache_on = (
            bool(self._global_cache_enabled)
            if self._global_cache_enabled is not None
            else (
                bool(self.mm_global_cache_enabled)
                if self.mm_global_cache_enabled is not None
                else (self.mm_global_cache is not None)
            )
        )
        use_global_cache = bool(global_cache_on and not is_health_check)
        try:
            if self.rank == 0:
                async with encode_state_condition:
                    encode_state_condition.notify_all()
            ctx = await self._prepare_encode_context_on_all_ranks(
                requests,
                modality,
                use_global_cache=use_global_cache,
                is_health_check=is_health_check,
            )
            mm_embedding = await self._compute_embedding(ctx, keep_on_gpu=keep_on_gpu)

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

    async def encode_cache_only_request(
        self, request: dict, modality: Optional[Modality] = None
    ) -> dict:
        if self.pull_pipeline is None:
            raise BadRequestError(
                "cache_only encode requires TP=1 mooncake pull-cache pipeline"
            )
        return await self.pull_pipeline.encode_cache_only(request, modality)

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

    async def send_to_host_ports(
        self, req_id: str, host: str, ports: List[int]
    ) -> bool:
        """Deliver staged ZMQ embeddings for ``req_id`` to one or more ``host:port`` peers."""
        state = (self.req_states or {}).get(req_id)
        if state is None:
            logger.warning(
                "MMEncoder.send_to_host_ports: no staged embedding for req_id=%s "
                "(already released or unknown)",
                req_id,
            )
            return False
        if len(ports) == 1:
            await self.send_to_destination(
                state, SendDestination.from_host_port(host, ports[0])
            )
        elif ports:
            await asyncio.gather(
                *(
                    self.send_to_destination(
                        state, SendDestination.from_host_port(host, p)
                    )
                    for p in ports
                )
            )
        return True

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
        if self._profiler_executor is None:
            self._profiler_executor = concurrent.futures.ThreadPoolExecutor(
                max_workers=1,
                thread_name_prefix="enc-profiler",
            )
        return self._profiler_executor

    def _step_profiler_sync(self, steps: int = 1) -> None:
        profiler = self.profiler
        if profiler is None or not profiler.is_active:
            return
        with self._get_model_forward_lock():
            for _ in range(steps):
                if not profiler.is_active:
                    break
                profiler.step()

    async def _maybe_step_profiler(self, steps: int = 1) -> None:
        profiler = self.profiler
        if profiler is None:
            return
        if isinstance(profiler, EncoderProfiler) and not profiler.is_active:
            return
        if not isinstance(profiler, EncoderProfiler):
            for _ in range(steps):
                profiler.step()
            return
        if self.pull_pipeline is not None:
            await self.pull_pipeline.run_on_vit_thread(self._step_profiler_sync, steps)
            return
        trace_job = None
        with self._get_model_forward_lock():
            for _ in range(steps):
                if not profiler.is_active:
                    break
                trace_job = profiler.step_defer_export()
                if trace_job is not None:
                    break
        if trace_job is not None:
            prof_obj, trace_path = trace_job
            loop = asyncio.get_running_loop()
            await loop.run_in_executor(
                self._get_profiler_executor(), prof_obj.export_chrome_trace, trace_path
            )

    async def start_profiler_async(
        self, req: ProfileReq, *, rank: Optional[int] = None
    ) -> Tuple[bool, Optional[str]]:
        if self.profiler is None:
            self.profiler = EncoderProfiler(self.rank if rank is None else rank)

        def _start() -> Tuple[bool, Optional[str]]:
            with self._get_model_forward_lock():
                return self.profiler.start(req)

        if self.pull_pipeline is not None:
            return await self.pull_pipeline.run_on_vit_thread(_start)
        return _start()

    async def stop_profiler_async(self) -> Tuple[bool, Optional[str]]:
        if self.profiler is None:
            return False, "profiling not initialized"
        if self.pull_pipeline is not None:

            def _stop() -> Tuple[bool, Optional[str]]:
                with self._get_model_forward_lock():
                    return self.profiler.stop()

            return await self.pull_pipeline.run_on_vit_thread(_stop)
        with self._get_model_forward_lock():
            ok, msg, trace_job = self.profiler.stop_defer_export()
        if trace_job is not None:
            prof_obj, trace_path = trace_job
            loop = asyncio.get_running_loop()
            await loop.run_in_executor(
                self._get_profiler_executor(), prof_obj.export_chrome_trace, trace_path
            )
        return ok, msg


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

    def _stop_detach_locked(self):
        if self.profiler is None:
            return False, "profiling not running", None
        prof_obj = self.profiler
        prof_obj.stop()
        filename = f"{self.prefix}-rank{self.rank}-{self.profile_id}.trace.json"
        trace_path = os.path.join(self.output_dir, filename)
        self.profiler = None
        self.steps_left = None
        return True, None, (prof_obj, trace_path)

    def _stop_locked(self):
        ok, msg, trace_job = self._stop_detach_locked()
        if trace_job is not None:
            prof_obj, trace_path = trace_job
            prof_obj.export_chrome_trace(trace_path)
            logger.info("Encoder profiling saved to: %s", trace_path)
        return ok, msg

    def step(self):
        with self._lock:
            if self.profiler is None:
                return
            self.profiler.step()
            if self.steps_left is not None:
                self.steps_left -= 1
                if self.steps_left <= 0:
                    self._stop_locked()

    def step_defer_export(self):
        with self._lock:
            if self.profiler is None:
                return None
            self.profiler.step()
            if self.steps_left is not None:
                self.steps_left -= 1
                if self.steps_left <= 0:
                    _, _, trace_job = self._stop_detach_locked()
                    return trace_job
            return None

    def stop(self):
        with self._lock:
            return self._stop_locked()

    def stop_defer_export(self):
        with self._lock:
            return self._stop_detach_locked()


async def run_encoder(
    server_args: ServerArgs, schedule_path, dist_init_method, rank: int
):
    encoder = MMEncoder(server_args, schedule_path, dist_init_method, rank)
    try:
        while True:
            request = await async_sock_recv(encoder.schedule_socket)
            await _handle_encoder_worker_request(encoder, request)
    finally:
        encoder.close()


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
    def _on_sigterm(_signum, _frame):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, _on_sigterm)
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
