import asyncio
import concurrent.futures
import contextlib
import ctypes
import hashlib
import logging
import os
import pickle
import time
import traceback
from abc import ABC, abstractmethod
from collections import OrderedDict
from dataclasses import dataclass, field
from functools import cached_property
from http import HTTPStatus
from typing import Any, Awaitable, Callable, Dict, Iterable, List, Optional, Set, Tuple

import msgspec
import numpy as np
import torch
import zmq
import zmq.asyncio

from sglang.srt.configs.device_config import DeviceConfig
from sglang.srt.configs.load_config import LoadConfig
from sglang.srt.configs.model_config import ModelConfig
from sglang.srt.constants import is_health_check_request
from sglang.srt.disaggregation.encoder.mm_meta import (
    MMMetaCache,
    batch_leaves,
    batch_meta_entries,
    compute_mm_meta,
)
from sglang.srt.disaggregation.encoder.preprocessor import (
    EncoderPreprocessor,
    EncoderPreprocessResult,
    _build_mm_aux_data as _build_mm_aux_data,
    _convert,
    _mm_grid_attrs,
)
from sglang.srt.disaggregation.encoder.receiver import (
    EmbeddingData,
    is_epd_accelerator,
)
from sglang.srt.disaggregation.encoder.request_image_cache import (
    RequestDigestCapacityError,
    RequestImageCache,
    RequestImageContentChangedError,
    RequestScopeAbortedError,
)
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
from sglang.srt.layers.dsv41_sm90 import dsv41_sm90_on, initialize_dsv41_sm90
from sglang.srt.managers.io_struct import (
    ProfileReq,
    ProfileReqType,
    async_sock_recv,
)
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
    publish,
)
from sglang.srt.server_args import ServerArgs
from sglang.srt.utils.network import (
    NetworkAddress,
    config_socket,
    configure_zmq_tcp_keepalive,
    get_local_ip_auto,
    get_zmq_socket,
    is_zmq_endpoint_ipv6,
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


async def _wait_zmq_tracker(tracker, timeout: float) -> None:
    """Await a ZMQ MessageTracker without consuming a ThreadPoolExecutor thread.

    With ``zmq_to_scheduler`` fan-out across TP ranks (e.g. 8 sends per part),
    ``asyncio.to_thread(tracker.wait, ...)`` easily saturates Python's default
    executor. Polling ``tracker.done`` keeps the zero-copy buffer pinned until
    libzmq releases it while using zero worker threads.
    """
    if not hasattr(tracker, "done"):
        await asyncio.get_running_loop().run_in_executor(None, tracker.wait, timeout)
        return
    if tracker.done:
        return
    deadline = time.monotonic() + timeout
    poll_interval = 0.001
    while not tracker.done:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise zmq.NotDone()
        await asyncio.sleep(min(poll_interval, remaining))
        poll_interval = min(poll_interval * 2.0, 0.01)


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
        error_code: Optional[int] = None,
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
        if error is not None and error_code is not None:
            meta["error_code"] = int(error_code)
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
    digest = hashlib.blake2b(pickle.dumps(signature), digest_size=16).digest()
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


# Media items whose preprocess metadata /encode keeps for decode's
# /preprocess_meta. Arbitrary; entries are a few hundred bytes.
_MM_META_CACHE_ENTRIES = 4096

# Pinned relay for Mooncake sends of shm-cache hits; 4 GiB holds dozens of
# full-size image spans. Arbitrary.
_GC_SEND_STAGING_BYTES = 4096 * 1024 * 1024


# Bound on a payload-free ZMQ ack; arbitrary, well above a live receiver's latency.
_ENCODER_ACK_SEND_TIMEOUT_S = 10.0

# Bounded history of req_ids released before/after encode so a racing
# /scheduler_receive_url fails fast instead of waiting ENCODER_REQ_TIMEOUT.
_MAX_EARLY_RELEASED_RIDS = 4096

def configure_encoder_cpu_threads() -> None:
    """Cap torch's intra-op threads for this encoder process.

    At torch's default (one thread per core, ~190 on an H20 node) each encoder
    spun 46-49 cores, and encoders sharing a pod ran into its CFS quota.
    """
    if (
        not envs.SGLANG_ENCODER_TORCH_NUM_THREADS.is_set()
        and "OMP_NUM_THREADS" in os.environ
    ):
        return
    torch.set_num_threads(envs.SGLANG_ENCODER_TORCH_NUM_THREADS.get())


class MMEncoder:
    # Class-level default for instances built without running __init__.
    dsv41_epd = False
    last_embedding_completed_at: Optional[float] = None

    @property
    def request_image_cache(self) -> Optional[RequestImageCache]:
        return getattr(getattr(self, "preprocessor", None), "request_image_cache", None)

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
        configure_worker_media_policy(get_mm())
        self.transfer_backend = get_disagg().encoder_transfer_backend
        self.use_mooncake = self.transfer_backend == "mooncake"
        self.rank = rank
        self.profiler = EncoderProfiler(rank)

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
        # No scheduler runs here; the encoder resolves the switch for its own role.
        initialize_dsv41_sm90(model_config=self.model_config)
        # Decode workers' /preprocess_meta and its cache, filled by /encode; the
        # ViT forward off the event loop, and EncoderScheduler pipelining.
        self.dsv41_epd = dsv41_sm90_on("epd")
        if self.dsv41_epd:
            configure_encoder_cpu_threads()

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
            model_meta_preprocessor=(
                getattr(self.model, "preprocess_mm_meta_for_encoder", None)
                if self.dsv41_epd
                else None
            ),
            encoder_media_processor_config=encoder_media_processor_config,
        )
        self.cache_namespace = build_processor_fingerprint(
            self.preprocessor,
            self.model_config.hf_config,
            extra={"encoder_model_path": self.model_config.model_path},
        )

        self.context = zmq.asyncio.Context(2)
        self.sync_context = zmq.Context()  # Reuse sync context for thread pool
        self.scheduler_send_sockets = {}
        self.scheduler_send_locks = {}
        self.executor = concurrent.futures.ThreadPoolExecutor(
            max_workers=10,
            thread_name_prefix="encoder-zmq-send",
        )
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
        self.mm_meta_cache = (
            MMMetaCache(_MM_META_CACHE_ENTRIES) if self.dsv41_epd else None
        )

        self._init_global_cache()

        if self.rank == 0:
            logger.info(
                f"Using transfer backend: {get_disagg().encoder_transfer_backend}"
            )

            if get_disagg().encoder_transfer_backend == "mooncake":
                self.local_ip = get_local_ip_auto()

                self.engine = get_mooncake_transfer_engine()
                if self.engine is None:
                    from sglang.srt.distributed.device_communicators.mooncake_transfer_engine import (
                        init_mooncake_transfer_engine,
                    )

                    self.engine = init_mooncake_transfer_engine(
                        hostname=self.local_ip,
                        gpu_id=self.gpu_id,
                        ib_device=(
                            get_disagg().disaggregation_ib_device
                            or get_exec().moe.mooncake_ib_device
                        ),
                    )

            self.req_states: Dict[str, ReqState] = {}
            # A DP caller can disappear before its encode creates ReqState.
            # Preserve that release intent until _acquire_encode_ref runs.
            self.abandoned_req_ids: Set[str] = set()
            # Need to ensure the NCCL launch order on rank0 matches the dispatch order rank>0
            self.encode_dispatch_lock = asyncio.Lock()

            if get_disagg().encoder_transfer_backend == "mooncake":
                # Sends from the shm cache come from unregistered host memory, and
                # a per-send registration does not take on this transfer engine
                # (register returns 0, transferSync then fails): relay them
                # through one buffer registered here.
                self._gc_send_staging = None
                self._gc_send_lock = asyncio.Lock()
                if (
                    self.mm_global_cache is not None
                    and get_mm().mm_global_cache_backend == "shm"
                ):
                    self._gc_send_staging = torch.empty(
                        _GC_SEND_STAGING_BYTES, dtype=torch.uint8, pin_memory=True
                    )
                    self.engine.register(
                        self._gc_send_staging.data_ptr(),
                        self._gc_send_staging.nbytes,
                    )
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
        self.mm_global_cache = None
        self.global_cache_tp_group = None
        if not self.mm_global_cache_enabled:
            return

        parallel = get_parallel()
        if parallel.tp_size > 1:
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
        from sglang.srt.mem_cache.embedding_store import (
            EmbeddingStoreFactory,
            model_fingerprint,
        )

        embedding_store = EmbeddingStoreFactory.create_backend(
            get_mm().mm_global_cache_backend,
        )
        if self.dsv41_epd and get_mm().mm_global_cache_backend == "shm":
            embedding_store.bind_model(
                model_fingerprint(
                    model_path=get_model().model_path,
                    revision=get_model().revision,
                    dtype=self._embedding_dtype,
                    dims_by_modality=self._embedding_dims,
                )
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

    def has_pending_embeddings(self) -> bool:
        return bool(getattr(self, "req_states", None))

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

    @cached_property
    def compute_executor(self) -> concurrent.futures.ThreadPoolExecutor:
        return concurrent.futures.ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="encoder-gpu"
        )

    @cached_property
    def _early_released_rids(self) -> OrderedDict:
        # A destination registration can arrive after its encode has failed.
        return OrderedDict()

    def _mark_early_released(
        self,
        req_id: str,
        *,
        error_msg: Optional[str] = None,
        error_code: Optional[int] = None,
    ) -> None:
        if not req_id or is_health_check_request(req_id):
            return
        rids = self._early_released_rids
        if error_code is not None or req_id not in rids:
            rids[req_id] = (error_code, error_msg)
        rids.move_to_end(req_id)
        while len(rids) > _MAX_EARLY_RELEASED_RIDS:
            rids.popitem(last=False)

    def record_early_failure(
        self, req_id: str, error_msg: str, error_code: int
    ) -> None:
        """Record the original failure status/reason before releasing req_id."""
        if getattr(self, "rank", 0) == 0:
            self._mark_early_released(
                req_id, error_msg=error_msg, error_code=int(error_code)
            )

    def _clear_early_released(self, req_id: str) -> None:
        self._early_released_rids.pop(req_id, None)

    def _raise_inactive_request_error(self, req_id: str) -> None:
        code, message = self._early_released_rids.get(req_id, (None, None))
        if code is not None:
            raise MMError(message or f"Encoder request failed: {req_id}", code=code)
        raise BadRequestError(f"Encoder request is not active: {req_id}")

    def _acquire_encode_ref(self, req_id: str) -> Optional[ReqState]:
        """Acquire a rank 0 encode ref before preprocessing can suspend."""
        if self.rank != 0:
            return None
        self._clear_early_released(req_id)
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
        image_cache = self.request_image_cache
        if image_cache is not None:
            image_cache.finish_request(req_id, cancelled=True)
        state = self.req_states.get(req_id)
        if state is None:
            if getattr(self, "rank", 0) == 0:
                self._mark_early_released(req_id)
                async with encode_state_condition:
                    encode_state_condition.notify_all()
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
        if getattr(self, "rank", 0) == 0:
            self._mark_early_released(req_id)
            async with encode_state_condition:
                encode_state_condition.notify_all()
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
            if req_id in self._early_released_rids:
                self._raise_inactive_request_error(req_id)
            # registration can beat /encode or its queued batch; only encode creates state
            try:
                async with encode_state_condition:
                    await asyncio.wait_for(
                        encode_state_condition.wait_for(
                            lambda: req_id in self.req_states
                            or req_id in self._early_released_rids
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
            self._raise_inactive_request_error(req_id)

        async with state.lifecycle_condition:
            if self.req_states.get(req_id) is not state or state.release_requested:
                self._raise_inactive_request_error(req_id)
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
        new_embeddings = self._run_feature_forward(
            get_feature_fn, mm_items, keep_on_gpu=True, reshape_2d=True
        )
        if encoder_metrics_collector is not None:
            encoder_metrics_collector.observe_model_forward(
                time.perf_counter() - forward_start, modality=modality.name.lower()
            )

        return self.slice_embedding(new_embeddings, (token_counts[i] for i in indices))

    @staticmethod
    def _run_feature_forward(
        get_feature_fn, mm_items, keep_on_gpu: bool, *, reshape_2d: bool = False
    ):
        with torch.inference_mode():
            embedding = get_feature_fn(mm_items)
            if not keep_on_gpu:
                embedding = embedding.cpu()
            if reshape_2d and embedding.ndim != 2:
                embedding = embedding.reshape(-1, embedding.shape[-1])
        return embedding

    def _on_encoder_device(self, fn, *args):
        # The current device is per-thread: pin this encoder's GPU first.
        device = getattr(self, "device", None)
        if device is not None:
            device_module = torch.get_device_module(device)
            if hasattr(device_module, "set_device"):
                device_module.set_device(self.gpu_id)
        return fn(*args)

    async def _feature_forward_off_loop(self, fn, *args):
        """Run a blocking GPU step on the dedicated compute worker when the V4.1
        switch is on: a forward takes hundreds of ms per image, and the loop
        must keep answering /health and the language side's metadata pulls."""
        if self.dsv41_epd:
            return await asyncio.get_running_loop().run_in_executor(
                self.compute_executor,
                self._on_encoder_device,
                fn,
                *args,
            )
        return fn(*args)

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
        prefetched_mm_items: Optional[List[Optional[List]]] = None,
    ) -> EncodeContext:
        """Flatten a batch of requests into one EncodeContext (single = N of 1)."""
        modality_str = modality.name.lower()
        preprocess_start = time.perf_counter()
        try:
            if prefetched_mm_items is not None:
                (
                    preprocess_result,
                    items_per_req,
                ) = await self.preprocessor.process_batch_mm_items(
                    requests, modality, prefetched_mm_items=prefetched_mm_items
                )
            else:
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
                if self.dsv41_epd:
                    preproc_exec = getattr(
                        getattr(self, "preprocessor", None), "preproc_executor", None
                    )
                    if preproc_exec is not None:
                        mm_hashes = await asyncio.get_running_loop().run_in_executor(
                            preproc_exec,
                            self._on_encoder_device,
                            self._calculate_hashes_from_features,
                            mm_feature,
                            preprocess_result,
                            modality,
                        )
                    else:
                        mm_hashes = await asyncio.to_thread(
                            self._on_encoder_device,
                            self._calculate_hashes_from_features,
                            mm_feature,
                            preprocess_result,
                            modality,
                        )
                else:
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
        prefetched_mm_items: Optional[List[Optional[List]]] = None,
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
                prefetched_mm_items=prefetched_mm_items,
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
            tp_group.all_gather_object(
                str(local_error) if local_error is not None else None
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
        if failure_code != HTTPStatus.INTERNAL_SERVER_ERROR:
            raise MMError(message, code=failure_code)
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
            new_slices = await self._feature_forward_off_loop(
                self._encode_missing,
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
            fallback_slices = await self._feature_forward_off_loop(
                self._encode_missing,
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
                mm_embedding = await self._feature_forward_off_loop(
                    self._assemble_global_cache_gpu,
                    ctx,
                    missing_indices,
                    fallback_indices,
                    new_slices,
                    fallback_slices,
                )
            else:
                mm_embedding = await self._feature_forward_off_loop(
                    self._assemble_global_cache_cpu,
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
                mm_embedding: torch.Tensor = await self._feature_forward_off_loop(
                    self._run_feature_forward,
                    ctx.get_feature_fn,
                    mm_items,
                    keep_on_gpu,
                )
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
            mr_already_registered = mm_data._mr_ptr == embedding.data_ptr()
            staging = self._gc_send_staging
            use_staging = (
                not mr_already_registered
                and staging is not None
                and embedding.nbytes <= staging.nbytes
            )
            per_send_mr = not mr_already_registered and not use_staging
            if use_staging:
                await self._gc_send_lock.acquire()
            elif per_send_mr:
                self.engine.register(embedding.data_ptr(), embedding.nbytes)
            transfer_error = None
            try:
                if use_staging:
                    src = embedding.reshape(-1).contiguous().view(torch.uint8)
                    staging[: embedding.nbytes].copy_(src)
                    if embedding.is_cuda:
                        torch.cuda.current_stream(embedding.device).synchronize()
                    send_ptr = staging.data_ptr()
                else:
                    send_ptr = embedding.data_ptr()
                _t_xfer_start = time.monotonic()
                xfer_ret = await self._run_mooncake_transfer(
                    session_id,
                    send_ptr,
                    buffer_address,
                    embedding.nbytes,
                )
            except BaseException as error:
                transfer_error = error
                raise
            finally:
                if use_staging:
                    self._gc_send_lock.release()
                if per_send_mr:
                    try:
                        self.engine.deregister(embedding.data_ptr())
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

        # Serialize data
        if get_disagg().encoder_transfer_backend == "mooncake":
            # Mooncake already pushed the embedding via RDMA;
            new_mm_data = mm_data.copy_without_embedding()
            serialized_data = pickle.dumps(new_mm_data)
            buffer = None
        else:
            new_mm_data = mm_data.copy_without_embedding()
            if new_mm_data.error_msg is not None:
                buffer = None
                serialized_data = pickle.dumps(new_mm_data)
            else:
                embedding_tensor = TensorWrapper(mm_data.embedding)
                serialized_data = pickle.dumps(new_mm_data)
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
                    if is_zmq_endpoint_ipv6(endpoint):
                        sock.setsockopt(zmq.IPV6, 1)
                    config_socket(sock, zmq.PUSH)
                    configure_zmq_tcp_keepalive(sock)
                    sock.setsockopt(zmq.RECONNECT_IVL_MAX, 5000)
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
                    asyncio.ensure_future(
                        _wait_zmq_tracker(tracker, self.send_timeout)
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
        # A gone receiver would hold a payload-free ack's thread for the whole
        # send timeout.
        send_timeout = (
            self.send_timeout
            if buffer is not None or not self.dsv41_epd
            else min(self.send_timeout, _ENCODER_ACK_SEND_TIMEOUT_S)
        )

        def send_with_socket():
            sock = self.sync_context.socket(zmq.PUSH)
            config_socket(sock, zmq.PUSH)
            sock.setsockopt(zmq.IMMEDIATE, 1)
            sock.setsockopt(zmq.SNDTIMEO, int(send_timeout * 1000))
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
                tracker.wait(timeout=send_timeout)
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
        return await await_task_completion_on_cancel(
            asyncio.get_running_loop().run_in_executor(
                None,
                self.engine.transfer_sync,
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
            self.engine.register(embedding.data_ptr(), embedding.nbytes)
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
            self.engine.deregister(mm_data._mr_ptr)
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
            if self.dsv41_epd:
                self.last_embedding_completed_at = time.monotonic()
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
        self,
        requests: List[dict],
        modality: Modality,
        *,
        compute_lock: Optional[asyncio.Lock] = None,
        prefetched_mm_items: Optional[List[Optional[List]]] = None,
    ) -> List[Tuple[int, int, int, Optional[str], Optional[int]]]:
        """Encode requests through one fused pipeline; encode() is the N=1 case.

        Fuse-or-not is EncoderScheduler policy, not an API fork. Health probes
        bypass caches and stage on CPU so completion confirms a model forward.
        ``compute_lock`` is held only around the forward and staging, so another
        batch can preprocess meanwhile; callers with TP followers hold their own
        lock around the whole call instead.
        """
        image_cache = self.request_image_cache
        if image_cache is not None and modality == Modality.IMAGE:
            for req in requests:
                image_cache.track_request(req["req_id"], req["mm_items"], "encode")
        states = [self._acquire_encode_ref(req["req_id"]) for req in requests]
        is_health_check = all(
            is_health_check_request(req["req_id"]) for req in requests
        )
        keep_on_gpu = self.use_mooncake and not is_health_check
        use_global_cache = self.mm_global_cache_enabled and not is_health_check
        results = [None] * len(requests)
        try:
            if self.rank == 0:
                async with encode_state_condition:
                    encode_state_condition.notify_all()
            prepare_kwargs = (
                {"prefetched_mm_items": prefetched_mm_items}
                if prefetched_mm_items is not None
                else {}
            )
            ctx = await self._prepare_encode_context_on_all_ranks(
                requests,
                modality,
                use_global_cache=use_global_cache,
                is_health_check=is_health_check,
                **prepare_kwargs,
            )
            self._cache_preprocess_meta(ctx, requests)
            async with (
                compute_lock if compute_lock is not None else contextlib.nullcontext()
            ):
                mm_embedding = await self._compute_embedding(
                    ctx, keep_on_gpu=keep_on_gpu
                )

                if self.profiler is not None:
                    for _ in requests:
                        self.profiler.step()

                results = self._stage_embeddings(
                    ctx, requests, mm_embedding, keep_on_gpu=keep_on_gpu
                )
                return results
        except Exception as e:
            results = self._stage_errors(requests, modality, e)
            return results
        finally:
            if image_cache is not None and modality == Modality.IMAGE:
                for req, result in zip(requests, results):
                    image_cache.finish_request(
                        req["req_id"], cancelled=result is None or bool(result[3])
                    )
            for state in states:
                await self._release_encode_ref(state)

    def _cache_preprocess_meta(self, ctx: EncodeContext, requests: List[dict]) -> None:
        if (
            self.rank != 0
            or ctx.is_health_check
            or self.mm_meta_cache is None
            or self.mm_meta_cache.capacity == 0
        ):
            return
        # Leaves are read now: the pipeline drops a request's mm_items after encode.
        leaves = batch_leaves(self.preprocessor, requests)
        self._create_background_task(self._store_preprocess_meta(ctx, leaves))

    async def _store_preprocess_meta(self, ctx: EncodeContext, leaves: List) -> None:
        """Key and slice the batch off the event loop, then fill the cache on it."""
        try:
            entries = await asyncio.to_thread(
                batch_meta_entries,
                preprocessor=self.preprocessor,
                model_type=self.model_type,
                modality=ctx.modality,
                leaves=leaves,
                result=ctx.preprocess_result,
                aux=ctx.aux_data,
            )
        except Exception:
            logger.warning("Failed to cache preprocess meta", exc_info=True)
            return
        for key, meta in entries:
            self.mm_meta_cache.put(key, meta)

    async def preprocess_meta(self, request: dict) -> dict:
        """Preprocess-only metadata for decode workers; no forward, no collective."""
        modality = Modality.from_str(request["modality"])
        if (
            modality == Modality.VIDEO
            and (
                self.server_args.mm_enable_dp_encoder
                if hasattr(self, "server_args")
                else get_mm().mm_enable_dp_encoder
            )
            and get_parallel().attn_tp_size > 1
        ):
            # Only this rank serves the request, so TP peers never join the
            # sharded video decode's collective.
            raise MMError(
                "preprocess_meta does not support TP-sharded video decode",
                code=HTTPStatus.NOT_IMPLEMENTED,
            )
        image_cache = self.request_image_cache
        if image_cache is not None and modality == Modality.IMAGE:
            image_cache.track_request(request["req_id"], request["mm_items"], "meta")
        succeeded = False
        try:
            result = await compute_mm_meta(
                preprocessor=self.preprocessor,
                cache=self.mm_meta_cache,
                model_type=self.model_type,
                embedding_dim=self._embedding_dims[modality],
                request=request,
            )
            succeeded = True
            return result
        except RequestDigestCapacityError as e:
            raise MMError(
                f"Failed to preprocess mm metadata: {e}",
                code=HTTPStatus.SERVICE_UNAVAILABLE,
            ) from e
        except (
            OSError,
            TypeError,
            ValueError,
            RequestScopeAbortedError,
            RequestImageContentChangedError,
        ) as e:
            # Match /encode's client-error semantics for unreadable media,
            # aborted scopes, mutated URLs, and invalid preprocess inputs.
            raise BadRequestError(f"Failed to preprocess mm metadata: {e}") from e
        finally:
            if image_cache is not None and modality == Modality.IMAGE:
                image_cache.finish_request(request["req_id"], cancelled=not succeeded)

    async def encode(
        self,
        mm_items,
        modality: Modality,
        req_id,
        num_parts,
        part_idx,
        hashes=None,
        compute_lock: Optional[asyncio.Lock] = None,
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
            compute_lock=compute_lock,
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


class EncoderProfiler:
    def __init__(self, rank: int):
        self.rank = rank
        self.profiler = None
        self.steps_left = None
        self.output_dir = None
        self.prefix = None
        self.profile_id = None

    def start(self, obj: ProfileReq):
        if self.profiler is not None:
            return False, "profiling already running"

        output_dir = obj.output_dir or os.getenv("SGLANG_TORCH_PROFILER_DIR", "/tmp")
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

    def step(self):
        if self.profiler is None:
            return
        self.profiler.step()
        if self.steps_left is not None:
            self.steps_left -= 1
            if self.steps_left <= 0:
                self.stop()

    def stop(self):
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
            encoder.profiler.start(request)
        else:
            encoder.profiler.stop()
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
