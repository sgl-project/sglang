import asyncio
import functools
import hashlib
import itertools
import json
import logging
import math
import random
import threading
import time
import uuid
import warnings
import weakref
from abc import ABC, abstractmethod
from array import array
from collections import OrderedDict, defaultdict
from contextlib import asynccontextmanager
from enum import IntEnum
from http import HTTPStatus
from typing import (
    TYPE_CHECKING,
    Any,
    Callable,
    Dict,
    List,
    Optional,
    Sequence,
    Tuple,
)

import aiohttp
import numpy as np
import torch
import uvicorn
import zmq
import zmq.asyncio
from aiohttp import ClientSession, ClientTimeout
from fastapi import FastAPI, HTTPException
from fastapi.responses import ORJSONResponse, Response
from transformers import PretrainedConfig

from sglang.srt.disaggregation.encoder.prefix_prewarm import EpdPrefixPrewarmRegistry
from sglang.srt.distributed.dsv41_shm_ipc import (
    shm_collectives_enabled,
    try_shm_all_reduce_flags,
)
from sglang.srt.distributed.parallel_state import get_mooncake_transfer_engine
from sglang.srt.environ import envs
from sglang.srt.hf_transformers import get_processor
from sglang.srt.layers.dsv41_sm90 import dsv41_sm90_on, dsv41_sm90_role
from sglang.srt.managers.io_struct import (
    AbortReq,
    EncoderDispatchErrorReq,
    GenerateReqInput,
    TokenizedGenerateReqInput,
)
from sglang.srt.managers.multimodal_processor import get_mm_processor, import_processors
from sglang.srt.managers.req_types import MultimodalInputs
from sglang.srt.mem_cache.events import attach_mm_routing_labels
from sglang.srt.multimodal.cache import media_preprocess_kwargs
from sglang.srt.multimodal.media_io import ImageData, VideoData
from sglang.srt.multimodal.modality import Modality
from sglang.srt.multimodal.token_space_mm_process.registry import (
    register_token_space_models,
)
from sglang.srt.multimodal.transport import determine_tensor_transport_mode
from sglang.srt.observability.trace import fastapi_telemetry_disabled_kwargs
from sglang.srt.runtime_context import (
    get_device,
    get_disagg,
    get_exec,
    get_mm,
    get_model,
    get_parallel,
    get_serving,
)
from sglang.srt.server_args import ServerArgs
from sglang.srt.utils.network import (
    NetworkAddress,
    get_local_ip_auto,
    get_zmq_socket_on_host,
)
from sglang.srt.utils.serialization import safe_pickle_loads

logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    from sglang.srt.managers.scheduler import Scheduler


def is_epd_accelerator(device: torch.device | str) -> bool:
    """Whether EPD copies tensors on ``device`` to CPU and syncs its stream."""
    # Not an allowlist: on NPU, torch_npu's transfer_to_npu made the old is_cuda
    # checks true as well, so naming devices would drop NPU's syncs.
    return torch.device(device).type != "cpu"


# Below the encoder's uvicorn keep-alive (HTTP_KEEP_ALIVE_S, 75 s), so a pooled
# connection is not reused just as the encoder closes it for idling.
_CLIENT_KEEPALIVE_S = 30.0


class _TimedSession:
    """A pooled session whose post() carries one caller's timeout: the session
    outlives that caller, so its own default would be another caller's."""

    def __init__(self, session, timeout):
        self._session = session
        self._timeout = timeout

    def post(self, url, **kwargs):
        kwargs.setdefault("timeout", self._timeout)
        return self._session.post(url, **kwargs)


class _LoopSessions:
    """One keep-alive session per event loop for a language rank's small encoder
    calls. A session per call opens a connection per call; at EPD rates that
    TIME_WAIT churn on the encoder host has dropped SYNs."""

    def __init__(self):
        self._sessions = weakref.WeakKeyDictionary()

    @asynccontextmanager
    async def session(self, timeout: aiohttp.ClientTimeout):
        if not (dsv41_sm90_on("epd") and dsv41_sm90_role() in ("prefill", "decode")):
            async with aiohttp.ClientSession(timeout=timeout) as session:
                yield session
            return
        loop = asyncio.get_running_loop()
        session = self._sessions.get(loop)
        if session is None or session.closed:
            session = aiohttp.ClientSession(
                connector=aiohttp.TCPConnector(
                    limit=0, keepalive_timeout=_CLIENT_KEEPALIVE_S
                )
            )
            self._sessions[loop] = session
        yield _TimedSession(session, timeout)


_encoder_client_sessions = _LoopSessions()


class _ReceiveRegistrationRunner:
    """Run encoder receive-URL registration off the scheduler thread."""

    def __init__(self, name: str):
        self.loop = asyncio.new_event_loop()
        self.thread = threading.Thread(target=self._run, daemon=True, name=name)
        self.thread.start()

    def _run(self) -> None:
        asyncio.set_event_loop(self.loop)
        self.loop.run_forever()

    def submit(self, coroutine):
        return asyncio.run_coroutine_threadsafe(coroutine, self.loop)


def _mark_keep_device_embedding(mm_inputs) -> None:
    """Tell general_mm_embed_routine not to copy embeddings back to CPU."""
    if mm_inputs is None:
        return
    for item in mm_inputs.mm_items:
        item.keep_device_embedding = True


class EncoderBootstrapServer:
    """Lightweight bootstrap server for dynamic encoder discovery.

    Built on FastAPI + uvicorn to match the style of
    :mod:`sglang.srt.entrypoints.http_server`.  Runs in a daemon thread so
    the language-only tokenizer manager's main loop is unblocked.

    The set of registered URLs is exposed as the ``urls`` list passed in at
    construction time.  Callers that want to observe registrations without
    going through HTTP -- typically a co-located :class:`MMReceiver` -- share
    that list by reference: register/unregister mutate it in place under an
    internal lock, and the receiver simply reads ``self.encode_urls`` (the
    same list).  When ``urls`` is ``None`` the server allocates its own list,
    accessible through :meth:`list_urls`.

    Health-check tuning is controlled by env vars
    ``SGLANG_ENCODER_BOOTSTRAP_HEALTH_CHECK_INTERVAL`` (seconds; 0 disables),
    ``SGLANG_ENCODER_BOOTSTRAP_HEALTH_CHECK_TIMEOUT`` (seconds), and
    ``SGLANG_ENCODER_BOOTSTRAP_EVICTED_TTL`` (seconds; 0 keeps probing
    forever). Explicit constructor args take precedence over the env vars.
    """

    def __init__(
        self,
        host: str,
        port: int,
        urls: Optional[List[str]] = None,
        health_check_interval: Optional[float] = None,
        health_check_timeout: Optional[float] = None,
        evicted_ttl: Optional[float] = None,
        on_change: Optional[Callable[[int, List[str]], None]] = None,
    ):
        self.host = host
        self.port = port
        self._urls: List[str] = urls if urls is not None else []
        self._lock = threading.Lock()
        # Bumped on every change of the URL set; on_change receives (version,
        # urls) outside the lock, so subscribers drop out-of-order snapshots.
        self._version = 0
        self._on_change = on_change
        self._server: Optional[uvicorn.Server] = None  # set in _run_server
        self._health_check_interval = (
            health_check_interval
            if health_check_interval is not None
            else envs.SGLANG_ENCODER_BOOTSTRAP_HEALTH_CHECK_INTERVAL.get()
        )
        self._health_check_timeout = (
            health_check_timeout
            if health_check_timeout is not None
            else envs.SGLANG_ENCODER_BOOTSTRAP_HEALTH_CHECK_TIMEOUT.get()
        )
        self._evicted_ttl = (
            evicted_ttl
            if evicted_ttl is not None
            else envs.SGLANG_ENCODER_BOOTSTRAP_EVICTED_TTL.get()
        )
        # Evict only after this many consecutive probe failures (a busy
        # encoder can miss a single 2s probe under load), and keep probing
        # evicted URLs so they re-register automatically once healthy.
        # Values are eviction timestamps; URLs older than ``_evicted_ttl``
        # (when > 0) are permanently dropped.
        self._health_fail_threshold = _HEALTH_FAIL_THRESHOLD
        self._health_fail_counts: Dict[str, int] = {}
        self._evicted_urls: Dict[str, float] = {}

        @asynccontextmanager
        async def lifespan(fast_api_app: FastAPI):
            task: Optional[asyncio.Task] = None
            if self._health_check_interval > 0:
                task = asyncio.create_task(self._health_check_loop())
            try:
                yield
            finally:
                if task is not None:
                    task.cancel()
                    try:
                        await task
                    except (asyncio.CancelledError, Exception):
                        pass

        self.app = FastAPI(
            lifespan=lifespan, openapi_url=None, **fastapi_telemetry_disabled_kwargs()
        )

        @self.app.get("/health")
        async def _health() -> Response:
            return Response("OK")

        @self.app.post("/register_encoder_url")
        async def _register(data: dict):
            url = data.get("url") if isinstance(data, dict) else None
            if not url:
                return ORJSONResponse(
                    {"error": "Missing or empty 'url' field"}, status_code=400
                )
            self.register(url)
            return Response("OK")

        @self.app.delete("/unregister_encoder_url")
        async def _unregister(data: dict):
            url = data.get("url") if isinstance(data, dict) else None
            if not url:
                return ORJSONResponse(
                    {"error": "Missing or empty 'url' field"}, status_code=400
                )
            self.unregister(url)
            return Response("OK")

        @self.app.get("/list_encoder_urls")
        async def _list():
            return {"encoder_urls": self.list_urls()}

        self.thread = threading.Thread(
            target=self._run_server, daemon=True, name="EncoderBootstrap"
        )
        self.thread.start()

    # ------------------------------------------------------------------ #
    # In-process API (thread-safe; safe to call from any thread)         #
    # ------------------------------------------------------------------ #
    def register(self, url: str) -> bool:
        """Add *url* if not already present.  Returns True if added."""
        with self._lock:
            self._health_fail_counts.pop(url, None)
            self._evicted_urls.pop(url, None)
            if url not in self._urls:
                self._urls.append(url)
                snapshot = self._changed_snapshot_locked()
            else:
                logger.debug(f"Encoder URL already registered: {url}")
                return False
        self._notify_change(snapshot)
        logger.info(f"Registered encoder URL: {url}")
        return True

    def unregister(self, url: str) -> bool:
        """Remove *url* if present.  Returns True if removed.

        An explicit unregister also drops the URL from the health-check
        revival set so it does not come back automatically.
        """
        with self._lock:
            removed = url in self._urls or url in self._evicted_urls
            if url in self._urls:
                self._urls.remove(url)
            self._evicted_urls.pop(url, None)
            self._health_fail_counts.pop(url, None)
            snapshot = self._changed_snapshot_locked() if removed else None
        if removed:
            self._notify_change(snapshot)
            logger.info(f"Unregistered encoder URL: {url}")
        return removed

    def snapshot(self) -> Tuple[int, List[str]]:
        """Version and URLs read together, for a subscriber that joins late."""
        with self._lock:
            return self._version, list(self._urls)

    def _changed_snapshot_locked(self) -> Optional[Tuple[int, List[str]]]:
        if self._on_change is None:
            return None
        self._version += 1
        return self._version, list(self._urls)

    def _notify_change(self, snapshot: Optional[Tuple[int, List[str]]]) -> None:
        if snapshot is not None and self._on_change is not None:
            self._on_change(*snapshot)

    def list_urls(self) -> List[str]:
        """Return a snapshot of all registered encoder URLs."""
        with self._lock:
            return list(self._urls)

    # ------------------------------------------------------------------ #
    # Health check                                                       #
    # ------------------------------------------------------------------ #
    async def _probe(self, session, url: str) -> bool:
        try:
            async with session.get(f"{url}/health") as resp:
                return resp.status == 200
        except Exception:
            return False

    async def _health_check_loop(self):
        """Probe registered (and previously evicted) encoders periodically.

        A URL is evicted only after ``_health_fail_threshold`` consecutive
        probe failures — a busy encoder may miss a single short-timeout probe
        under load. Evicted URLs keep being probed and re-register
        automatically once they respond again. After ``_evicted_ttl`` seconds
        without a successful probe (when > 0), they are permanently dropped
        so a dead encoder does not get probed forever.
        """

        timeout = ClientTimeout(total=self._health_check_timeout)
        while True:
            try:
                await asyncio.sleep(self._health_check_interval)
                now = time.time()
                with self._lock:
                    expired = []
                    if self._evicted_ttl > 0:
                        expired = [
                            url
                            for url, ts in self._evicted_urls.items()
                            if now - ts >= self._evicted_ttl
                        ]
                        for url in expired:
                            self._evicted_urls.pop(url, None)
                            self._health_fail_counts.pop(url, None)
                    candidates = list(
                        dict.fromkeys(self._urls + list(self._evicted_urls))
                    )
                if expired:
                    logger.warning(
                        f"Health check permanently dropped {len(expired)} "
                        f"encoder(s) after {self._evicted_ttl}s unhealthy: "
                        f"{expired}"
                    )
                if not candidates:
                    continue
                async with ClientSession(timeout=timeout) as session:
                    results = await asyncio.gather(
                        *(self._probe(session, url) for url in candidates),
                        return_exceptions=True,
                    )
                evicted, revived = [], []
                with self._lock:
                    for url, ok in zip(candidates, results):
                        # An unregister during the probe must not let its
                        # result put the URL back.
                        if url not in self._urls and url not in self._evicted_urls:
                            continue
                        if ok is True:
                            self._health_fail_counts.pop(url, None)
                            if url in self._evicted_urls:
                                self._evicted_urls.pop(url, None)
                                if url not in self._urls:
                                    self._urls.append(url)
                                revived.append(url)
                        else:
                            if url in self._evicted_urls:
                                continue
                            count = self._health_fail_counts.get(url, 0) + 1
                            self._health_fail_counts[url] = count
                            if count >= self._health_fail_threshold:
                                if url in self._urls:
                                    self._urls.remove(url)
                                self._evicted_urls[url] = now
                                self._health_fail_counts.pop(url, None)
                                evicted.append(url)
                    snapshot = (
                        self._changed_snapshot_locked() if evicted or revived else None
                    )
                if snapshot is not None:
                    self._notify_change(snapshot)
                if revived:
                    logger.info(
                        f"Health check revived {len(revived)} encoder(s): {revived}"
                    )
                if evicted:
                    logger.warning(
                        f"Health check evicted {len(evicted)} encoder(s) after "
                        f"{self._health_fail_threshold} consecutive failures "
                        f"(will re-add when healthy): {evicted}"
                    )
            except asyncio.CancelledError:
                raise
            except Exception as e:
                logger.error(f"Health check loop error: {e}", exc_info=True)

    # ------------------------------------------------------------------ #
    # Lifecycle                                                          #
    # ------------------------------------------------------------------ #
    def _run_server(self):
        config = uvicorn.Config(
            self.app,
            host=self.host,
            port=self.port,
            log_level="warning",
            access_log=False,
            loop="auto",
        )
        self._server = uvicorn.Server(config)
        logger.info(
            f"EncoderBootstrapServer starting on {self.host}:{self.port} "
            f"(health_check every {self._health_check_interval}s, "
            f"timeout {self._health_check_timeout}s)"
        )
        try:
            self._server.run()
        except Exception as e:
            logger.error(f"EncoderBootstrapServer error: {e}", exc_info=True)

    def close(self):
        if self._server is not None:
            # uvicorn polls should_exit on its own event loop; thread-safe.
            self._server.should_exit = True
            logger.info("Stopping EncoderBootstrapServer...")
        if self.thread.is_alive():
            self.thread.join(timeout=5)
            logger.info("EncoderBootstrapServer thread stopped")


def _grpc_target(url: str) -> str:
    if url.startswith("grpc://"):
        return url[len("grpc://") :]
    if url.startswith("grpcs://"):
        raise ValueError("grpcs:// is not supported; use grpc://")
    return url


def _normalize_embedding_ports(embedding_port):
    if embedding_port is None:
        return []
    if isinstance(embedding_port, list):
        return embedding_port
    return [embedding_port]


async def _grpc_scheduler_receive_url(target, req_id, receive_url, receive_count):
    import grpc

    from sglang.encoder.v1 import encoder_pb2, encoder_pb2_grpc

    timeout_secs = envs.SGLANG_ENCODER_GRPC_TIMEOUT_SECS.get()
    channel = grpc.aio.insecure_channel(target)
    stub = encoder_pb2_grpc.SglangEncoderStub(channel)
    try:
        await stub.SchedulerReceiveUrl(
            encoder_pb2.SchedulerReceiveUrlRequest(
                req_id=req_id,
                receive_url=receive_url,
                receive_count=receive_count,
            ),
            timeout=timeout_secs,
        )
    finally:
        await channel.close()


def _grpc_encode_request(target, encode_request):
    import grpc

    from sglang.encoder.v1 import encoder_pb2, encoder_pb2_grpc

    timeout_secs = envs.SGLANG_ENCODER_GRPC_TIMEOUT_SECS.get()
    channel = grpc.insecure_channel(target)
    stub = encoder_pb2_grpc.SglangEncoderStub(channel)
    try:
        response = stub.Encode(
            encoder_pb2.EncodeRequest(
                mm_items=encode_request["mm_items"],
                req_id=encode_request["req_id"],
                num_parts=encode_request["num_parts"],
                part_idx=encode_request["part_idx"],
                prefill_host=encode_request["prefill_host"],
                embedding_port=_normalize_embedding_ports(
                    encode_request["embedding_port"]
                ),
            ),
            timeout=timeout_secs,
        )
        return response
    finally:
        channel.close()


async def _gather_blocking_grpc_calls(calls):
    """Wait for synchronous gRPC threads to stop before propagating cancellation."""
    future = asyncio.gather(*calls, return_exceptions=True)
    try:
        results = await asyncio.shield(future)
    except asyncio.CancelledError:
        results = await asyncio.shield(future)
        for result in results:
            if isinstance(result, Exception):
                logger.error("gRPC call failed while draining cancellation: %s", result)
        raise

    for result in results:
        if isinstance(result, Exception):
            raise result
    return results


class EmbeddingData:
    def __init__(
        self,
        req_id,
        num_parts,
        part_idx,
        grid_dim,
        modality,
        embedding=None,
        embedding_shape=None,
        error_msg=None,
        error_code=None,
        **kwargs,
    ):
        self.req_id = req_id
        self.num_parts = num_parts
        self.part_idx = part_idx
        self.grid_dim = grid_dim
        self.modality = modality
        self.embedding = embedding
        self.send_time = None
        self.dtype = embedding.dtype if embedding is not None else None
        if embedding_shape is not None:
            self.shape = embedding_shape
        else:
            self.shape = list(embedding.shape) if embedding is not None else None
        # Encoder-side mooncake MR for `embedding`. Underscored so
        # copy_without_embedding drops this process-local address.
        self._mr_ptr: Optional[int] = None
        self.error_msg = error_msg
        # Coerce to plain int: this object crosses process boundaries via
        # safe_pickle_loads, whose allowlist blocks http.HTTPStatus.
        self.error_code = int(error_code) if error_code is not None else None
        # Store additional metadata (e.g., video_timestamps for qwen3_vl)
        for key, value in kwargs.items():
            setattr(self, key, value)

    def get_grid(self):
        """Get the grid dimension of the embedding, used for image/video/audio."""
        return self.grid_dim

    def get_embedding(self):
        return self.embedding

    def __repr__(self):
        return f"EmbeddingData(req_id={self.req_id}, num_parts={self.num_parts}, part_idx={self.part_idx}) error_msg={self.error_msg}"

    def copy_without_embedding(self):
        new_data = EmbeddingData(
            req_id=self.req_id,
            num_parts=self.num_parts,
            part_idx=self.part_idx,
            grid_dim=self.grid_dim,
            modality=self.modality,
            embedding=None,
            embedding_shape=self.shape,
            error_msg=self.error_msg,
            error_code=self.error_code,
        )
        for key, value in self.__dict__.items():
            if key.startswith("_") or key == "embedding":
                continue
            setattr(new_data, key, value)
        return new_data


# Modality -> (list attr name, whether to flatten grid for that list)
_MODALITY_GRID_ATTRS = {
    Modality.IMAGE: ("img_grid_thw", False),
    Modality.VIDEO: ("video_grid_thw", False),
    Modality.AUDIO: ("audio_feature_lens", True),
}
# Per-part video metadata for EPD. Tensor attrs cat on dim=0 across parts;
# others chain as lists. video_meta_attrs_for(model_type) resolves the active
# set per instance so non-MiMo runs skip the MiMo audio fields entirely.
_GENERAL_VIDEO_META_ATTRS = (
    "video_timestamps",
    "second_per_grid_ts",
)
_GENERAL_IMAGE_META_ATTRS = ("original_image_sizes",)
# MiMo-VL audio-in-video fields; appended only when model_type is MiMo.
_MIMO_VIDEO_AUDIO_META_ATTRS = (
    "video_audio_feature_lens",
    "video_audio_segment_lens_flat",
    "video_audio_per_video_num_units",
    "video_audio_embedding",
)
_VIDEO_META_TENSOR_ATTRS = ("video_audio_feature_lens", "video_audio_embedding")


def video_meta_attrs_for(model_type: Optional[str]) -> tuple:
    """Video-meta attrs for model_type. MiMo appends its audio-in-video fields."""
    attrs = _GENERAL_VIDEO_META_ATTRS
    if model_type and "mimo" in model_type.lower():
        attrs = attrs + _MIMO_VIDEO_AUDIO_META_ATTRS
    return attrs


def _cat_grid(dims, flatten_items=False):
    """Concatenate non-None grid entries; supports tensor/ndarray/list inputs."""

    def _to_tensor(g):
        if isinstance(g, torch.Tensor):
            return g.cpu() if is_epd_accelerator(g.device) else g
        if isinstance(g, np.ndarray):
            return torch.from_numpy(g)
        return torch.as_tensor(g)

    valid = []
    for g in dims:
        if g is None:
            continue
        t = _to_tensor(g)
        if flatten_items:
            t = t.flatten()
        elif t.ndim == 0:
            # Keep cat semantics stable for scalar-like metadata.
            t = t.unsqueeze(0)
        valid.append(t)

    return torch.cat(valid, dim=0) if valid else None


class MultiModalEmbeddingData(EmbeddingData):
    def __init__(
        self,
        part_idx,
        num_parts,
        req_id,
        grid_dim,
        modality,
        embedding,
        embedding_shape,
        model_type: Optional[str] = None,
        **kwargs,
    ):
        super().__init__(
            req_id,
            num_parts,
            part_idx,
            grid_dim,
            modality,
            embedding,
            embedding_shape,
            **kwargs,
        )
        self.video_meta_attrs = video_meta_attrs_for(model_type)
        self.img_grid_thw = [None] * num_parts
        self.video_grid_thw = [None] * num_parts
        self.audio_feature_lens = [None] * num_parts
        for attr in _GENERAL_IMAGE_META_ATTRS:
            setattr(self, attr, [None] * num_parts)
        self.modality_list = [
            modality if part_idx == i else None for i in range(num_parts)
        ]
        self.ready_list = [i == part_idx for i in range(num_parts)]
        self.embedding_list = [
            embedding if i == part_idx else None for i in range(num_parts)
        ]
        self.embedding_shape_list = [
            embedding_shape if i == part_idx else None for i in range(num_parts)
        ]
        for attr in self.video_meta_attrs:
            setattr(self, attr, [None] * num_parts)

        self._set_part_grid(part_idx, modality, self.get_grid())
        if modality == Modality.VIDEO:
            self._set_video_meta_for_part(part_idx, kwargs)
        if modality == Modality.IMAGE:
            self._set_image_meta_for_part(part_idx, kwargs)

    def _set_image_meta_for_part(self, part_idx, source):
        for attr_name in _GENERAL_IMAGE_META_ATTRS:
            val = (
                source.get(attr_name)
                if isinstance(source, dict)
                else getattr(source, attr_name, None)
            )
            if val is not None:
                getattr(self, attr_name)[part_idx] = val

    def _set_part_grid(self, part_idx, modality, grid):
        """Set the grid for one part according to modality (IMAGE/VIDEO/AUDIO)."""
        spec = _MODALITY_GRID_ATTRS.get(modality)
        if spec is None:
            raise ValueError(f"Invalid modality: {modality}")
        attr_name, flatten = spec
        value = grid.flatten() if flatten else grid
        getattr(self, attr_name)[part_idx] = value

    def _set_video_meta_for_part(self, part_idx, source):
        """Copy video_timestamps and second_per_grid_ts from source (dict or object)."""
        for attr_name in self.video_meta_attrs:
            val = (
                source.get(attr_name)
                if isinstance(source, dict)
                else getattr(source, attr_name, None)
            )
            if val is not None:
                getattr(self, attr_name)[part_idx] = val

    @classmethod
    def from_embedding_data(
        cls,
        embedding_data: EmbeddingData,
        model_type: Optional[str] = None,
    ):
        """Create MultiModalEmbeddingData from an EmbeddingData instance."""
        _validate_embedding_part(embedding_data)
        # Only forward known optional attrs (e.g. video metadata) so they land on the instance
        extra = {}
        for attr in video_meta_attrs_for(model_type):
            val = getattr(embedding_data, attr, None)
            if val is not None:
                extra[attr] = val
        for attr in _GENERAL_IMAGE_META_ATTRS:
            val = getattr(embedding_data, attr, None)
            if val is not None:
                extra[attr] = val
        if embedding_data.dtype is not None:
            extra["dtype"] = embedding_data.dtype
        mm_data = cls(
            part_idx=embedding_data.part_idx,
            num_parts=embedding_data.num_parts,
            req_id=embedding_data.req_id,
            grid_dim=embedding_data.grid_dim,
            modality=embedding_data.modality,
            embedding=embedding_data.embedding,
            embedding_shape=embedding_data.shape,
            model_type=model_type,
            **extra,
        )
        mm_data.send_time = embedding_data.send_time
        return mm_data

    def __repr__(self):
        return f"MultiModalEmbeddingData(req_id={self.req_id}, num_parts={self.num_parts}, part_idx={self.part_idx}, modality={self.modality})"

    def get_embedding(self, is_concat=False):
        if is_concat:
            groups = defaultdict(list)
            for i, e in enumerate(self.embedding_list):
                if e is not None:
                    groups[self.modality_list[i]].append(e)
            return {mod: torch.cat(tensors, dim=0) for mod, tensors in groups.items()}
        return self.embedding_list

    @property
    def ready(self):
        return sum(self.ready_list) == self.num_parts

    def get_mm_extra_meta(self):
        """Build kwargs for mm_processor.get_mm_data() from grid and optional video meta."""
        kwargs = {
            "img_grid_thw": _cat_grid(self.img_grid_thw),
            "video_grid_thw": _cat_grid(self.video_grid_thw),
            "audio_feature_lens": _cat_grid(
                self.audio_feature_lens, flatten_items=True
            ),
        }
        for attr in self.video_meta_attrs:
            lst = getattr(self, attr, None)
            if not lst:
                continue
            valid = [a for a in lst if a is not None]
            if not valid:
                continue
            if attr in _VIDEO_META_TENSOR_ATTRS:
                kwargs[attr] = torch.cat(valid, dim=0)
            else:
                kwargs[attr] = list(itertools.chain(*valid))
        for attr in _GENERAL_IMAGE_META_ATTRS:
            valid = [value for value in getattr(self, attr) if value is not None]
            if valid:
                kwargs[attr] = list(itertools.chain(*valid))
        return kwargs

    def add(self, embedding_data: EmbeddingData):
        _validate_embedding_part(embedding_data, current=self)
        pid = embedding_data.part_idx
        self.ready_list[pid] = True
        self.modality_list[pid] = embedding_data.modality
        self.embedding_list[pid] = embedding_data.get_embedding()
        self.embedding_shape_list[pid] = embedding_data.shape
        self._set_part_grid(pid, embedding_data.modality, embedding_data.get_grid())
        if embedding_data.modality == Modality.VIDEO:
            self._set_video_meta_for_part(pid, embedding_data)
        if embedding_data.modality == Modality.IMAGE:
            self._set_image_meta_for_part(pid, embedding_data)


def _validate_embedding_part(
    embedding_data: EmbeddingData,
    current: Optional[MultiModalEmbeddingData] = None,
) -> None:
    """Reject malformed part metadata before indexing aggregation buffers."""
    if not isinstance(embedding_data, EmbeddingData):
        raise ValueError(f"expected EmbeddingData, got {type(embedding_data).__name__}")
    if (
        not isinstance(embedding_data.num_parts, int)
        or isinstance(embedding_data.num_parts, bool)
        or embedding_data.num_parts <= 0
    ):
        raise ValueError("num_parts must be a positive integer")
    if (
        not isinstance(embedding_data.part_idx, int)
        or isinstance(embedding_data.part_idx, bool)
        or embedding_data.part_idx < 0
        or embedding_data.part_idx >= embedding_data.num_parts
    ):
        raise ValueError(
            f"part_idx must be in [0, {embedding_data.num_parts}), "
            f"got {embedding_data.part_idx}"
        )
    if current is None:
        return
    if current.req_id != embedding_data.req_id:
        raise ValueError(
            f"embedding req_id mismatch: expected {current.req_id}, "
            f"got {embedding_data.req_id}"
        )
    if current.num_parts != embedding_data.num_parts:
        raise ValueError(
            f"num_parts changed from {current.num_parts} to {embedding_data.num_parts}"
        )
    if current.ready_list[embedding_data.part_idx]:
        raise ValueError(f"duplicate embedding part {embedding_data.part_idx}")


def _aggregate_embedding_part(current, recv_obj, model_type):
    """Fold one received part into the aggregate (the first part creates it)."""
    if current is None:
        return MultiModalEmbeddingData.from_embedding_data(
            recv_obj, model_type=model_type
        )
    current.add(recv_obj)
    return current


def epd_decode_uses_meta_only(disagg, mm_receiver: "MMReceiverBase") -> bool:
    """A language-only decode worker never embeds multimodal tokens, so it
    asks the encoder for preprocess metadata instead of the embedding."""
    return (
        mm_receiver.dsv41_epd
        and mm_receiver.serves_preprocess_meta
        and disagg.language_only
        and disagg.disaggregation_mode == "decode"
        and disagg.encoder_transfer_backend in ("zmq_to_scheduler", "mooncake")
    )


def epd_meta_covers_request(request_obj) -> bool:
    """Whether preprocess metadata alone can rebuild this request's layout.

    Video is excluded: Qwen3-VL/3.5 split one grid into per-frame-group items
    that a per-grid hash cannot cover, MiMo derives audio from the video file,
    and a TP-sharded GLM decode cannot run on one encoder rank.
    """
    return not request_obj.video_data


def _meta_part_to_embedding_data(meta: dict, req_id: str) -> EmbeddingData:
    """One /preprocess_meta response as the metadata-only twin of an encode part."""
    aux = {}
    for key, value in (meta.get("aux") or {}).items():
        aux[key] = torch.tensor(value) if key in _VIDEO_META_TENSOR_ATTRS else value
    return EmbeddingData(
        req_id,
        meta["num_parts"],
        meta["part_idx"],
        torch.tensor(meta["grid_thw"]),
        Modality.from_str(meta["modality"]),
        embedding_shape=[sum(meta["token_counts"]), meta["embedding_dim"]],
        **aux,
    )


def _parse_verified_identities(meta: dict, expected_len: int) -> List[Optional[bytes]]:
    """Decode optional server-authored 32-byte hex identities from encoder metadata."""
    raw = meta.get("verified_identities")
    if not isinstance(raw, list) or len(raw) != expected_len:
        return [None] * expected_len
    parsed: List[Optional[bytes]] = []
    for entry in raw:
        if isinstance(entry, str) and len(entry) == 64:
            try:
                digest = bytes.fromhex(entry)
                if len(digest) == 32:
                    parsed.append(digest)
                    continue
            except ValueError:
                pass
        parsed.append(None)
    return parsed


def _extract_cpu_staged_embedding(
    emb: torch.Tensor,
    gpu_buffer: torch.Tensor,
    cpu_staged_parts: Sequence[Tuple[int, int, torch.Tensor]],
) -> Optional[torch.Tensor]:
    """Return a CPU tensor view with the exact raw bytes of pooled GPU slice
    ``emb``, or None if ``emb`` does not lie contiguously inside ``gpu_buffer``."""
    if (
        not isinstance(emb, torch.Tensor)
        or not emb.is_cuda
        or not emb.is_contiguous()
        or emb.layout != torch.strided
        or emb.is_quantized
        or emb.is_conj()
        or emb.is_neg()
        or emb.device != gpu_buffer.device
    ):
        return None
    nbytes = emb.nbytes
    if nbytes == 0:
        # Zero-element views can report data_ptr() == 0 in PyTorch; their hash
        # depends only on dtype, shape, and empty bytes.
        return torch.empty(emb.shape, dtype=emb.dtype, device="cpu")
    base_ptr = gpu_buffer.data_ptr()
    buf_nbytes = gpu_buffer.nbytes
    rel_start = emb.data_ptr() - base_ptr
    rel_end = rel_start + nbytes
    if rel_start < 0 or rel_end > buf_nbytes:
        return None
    pieces: List[torch.Tensor] = []
    cursor = rel_start
    for part_start, part_end, u8 in cpu_staged_parts:
        if part_end <= cursor:
            continue
        if part_start > cursor:
            return None
        slice_start = cursor - part_start
        slice_end = min(part_end, rel_end) - part_start
        pieces.append(u8[slice_start:slice_end])
        cursor += slice_end - slice_start
        if cursor == rel_end:
            break
    if cursor != rel_end:
        return None
    raw = pieces[0] if len(pieces) == 1 else torch.cat(pieces, dim=0)
    try:
        return raw.view(emb.dtype).reshape(emb.shape)
    except RuntimeError:
        return raw.clone().view(emb.dtype).reshape(emb.shape)


def _assign_cpu_identities(
    mm_items,
    cpu_embedding_resolver: Callable[[Any], Optional[torch.Tensor]],
) -> None:
    """Compute bit-identical BLAKE3 identities on CPU for pooled GPU items
    when encoder metadata is absent, matching ``set_pad_value()`` semantics."""
    from sglang.srt.multimodal.cache import identity as mm_identity

    for item in mm_items:
        if item.identity is not None or item.feature is not None:
            continue
        cpu_emb = cpu_embedding_resolver(item)
        if cpu_emb is None:
            continue
        hash_hint = item.hash
        cpu_identity = mm_identity.resolve_multimodal_item_identity(
            existing_hash=hash_hint,
            feature=None,
            precomputed_embeddings=cpu_emb,
            modality=item.modality.name,
            input_format=item.format.name,
            metadata=item.model_specific_data,
            namespace=item.processor_fingerprint,
        )
        item.set_identity(cpu_identity)
        if hash_hint is not None:
            item.hash = hash_hint


def _assign_item_hashes(
    mm_items,
    hashes_by_modality: Dict[Modality, List[int]],
    verified_identities_by_modality: Optional[Dict[Modality, List[Optional[bytes]]]] = None,
    *,
    cpu_embedding_resolver: Optional[Callable[[Any], Optional[torch.Tensor]]] = None,
) -> bool:
    """Bind encoder-side per-grid hashes (and optional server-verified 32-byte
    identities) to items in prompt order so pad values exist without hashing GPU
    embeddings. False when the counts disagree."""
    remaining = {
        modality: list(hashes) for modality, hashes in hashes_by_modality.items()
    }
    remaining_verified = (
        {
            modality: list(ids)
            for modality, ids in verified_identities_by_modality.items()
        }
        if verified_identities_by_modality is not None
        else {}
    )
    mm_identity = None
    for item in mm_items:
        hashes = remaining.get(item.modality)
        if not hashes:
            logger.warning(
                "Encoder preprocess meta has no hash for %s item", item.modality.name
            )
            return False
        verified_list = remaining_verified.get(item.modality)
        verified_id = verified_list.pop(0) if verified_list else None
        h = hashes.pop(0)
        if (
            verified_id is None
            and cpu_embedding_resolver is not None
            and item.feature is None
        ):
            cpu_emb = cpu_embedding_resolver(item)
            if cpu_emb is not None:
                if mm_identity is None:
                    from sglang.srt.multimodal.cache import (
                        identity as mm_identity_mod,
                    )

                    mm_identity = mm_identity_mod
                verified_id = mm_identity.resolve_multimodal_item_identity(
                    existing_hash=h,
                    feature=None,
                    precomputed_embeddings=cpu_emb,
                    modality=item.modality.name,
                    input_format=item.format.name,
                    metadata=item.model_specific_data,
                    namespace=item.processor_fingerprint,
                )
        if (
            verified_id is not None
            and len(verified_id) == 32
            and item.feature is None
            and not envs.SGLANG_MM_SKIP_COMPUTE_HASH.get()
        ):
            item.set_identity(verified_id)
            item.hash = h
        else:
            item.set_hash(h)
    return True


def build_mm_inputs_from_meta(
    metas: List[dict], req_id: str, mm_processor, prompt, model_type
):
    """Rebuild mm_inputs from preprocess metadata alone (no embedding)."""
    aggregate = None
    hashes_by_modality: Dict[Modality, List[int]] = defaultdict(list)
    verified_by_modality: Dict[Modality, List[Optional[bytes]]] = defaultdict(list)
    for meta in sorted(metas, key=lambda m: m["part_idx"]):
        part = _meta_part_to_embedding_data(meta, req_id)
        aggregate = _aggregate_embedding_part(aggregate, part, model_type)
        part_hashes = [int(h) for h in meta["hashes"]]
        hashes_by_modality[part.modality].extend(part_hashes)
        verified_by_modality[part.modality].extend(
            _parse_verified_identities(meta, len(part_hashes))
        )
    if aggregate is None or not aggregate.ready:
        return None
    output = mm_processor.get_mm_data(prompt, None, **aggregate.get_mm_extra_meta())
    if output is None or not _assign_item_hashes(
        output.mm_items, hashes_by_modality, verified_by_modality
    ):
        return None
    return output


class WaitingMMRequestStatus(IntEnum):
    FAIL = -1
    PENDING = 0
    SUCCESS = 1
    TIMEOUT = -2


def _select_mm_processor_prompt(recv_req, mm_processor):
    """Mirror tokenizer-side prompt selection for scheduler-side EPD rebuilds."""
    # The scheduler holds input_ids as array("q"); processors accept str or
    # list[int], not array.
    input_ids = None if recv_req.input_ids is None else list(recv_req.input_ids)
    if mm_processor.prefer_tokenized_input and input_ids is not None:
        return input_ids
    return recv_req.input_text or input_ids


def _encoder_request_id(request) -> str:
    """Wire identity preserved across scheduler IPC; independent of reusable rid."""
    encoder_req_id = getattr(request, "encoder_req_id", None)
    return (
        encoder_req_id
        if isinstance(encoder_req_id, str) and encoder_req_id
        else request.rid
    )


def create_part_req_id(original_req_id: str, part_idx: int) -> str:
    """Create a unique part request ID by appending part index suffix."""
    return f"{original_req_id}_local_part_{part_idx}"


def extract_original_req_id(part_req_id: str) -> str:
    """Extract the original request ID from a part request ID."""
    if "_local_part_" in part_req_id:
        return part_req_id.rsplit("_local_part_", 1)[0]
    return part_req_id


def _resolve_embedding_part_request_id(
    embedding_data: object, expected_req_id: Optional[str] = None
) -> Optional[str]:
    """Validate and normalize an embedding part ID for safe routing."""
    expected = (
        f" for expected rid={expected_req_id}" if expected_req_id is not None else ""
    )
    if not isinstance(embedding_data, EmbeddingData):
        logger.warning("Dropping non-embedding data%s", expected)
        return None
    if not isinstance(embedding_data.req_id, str):
        logger.warning("Dropping embedding data with a non-string req_id%s", expected)
        return None
    original_req_id = extract_original_req_id(embedding_data.req_id)
    if expected_req_id is not None and original_req_id != expected_req_id:
        logger.warning(
            "Dropping stale embedding data: expected rid=%s, got rid=%s "
            "(likely from ZMQ port reuse)",
            expected_req_id,
            embedding_data.req_id,
        )
        return None
    embedding_data.req_id = original_req_id
    return original_req_id


def _embedding_part_matches_request(
    embedding_data: object, expected_req_id: str
) -> bool:
    """Normalize a matching part ID; reject stale data from a reused socket."""
    return (
        _resolve_embedding_part_request_id(embedding_data, expected_req_id) is not None
    )


def _request_image_scope(request_obj):
    """Shared P/D attempt identity; transport/abort IDs remain independent.

    Do not use rid or URL alone: clients may reuse them. Without a PD
    bootstrap tuple, keep the uncached-reference behavior.
    """
    host = getattr(request_obj, "bootstrap_host", None)
    port = getattr(request_obj, "bootstrap_port", None)
    room = getattr(request_obj, "bootstrap_room", None)
    if (
        not isinstance(host, str)
        or not host
        or type(port) is not int
        or not 0 < port < 65536
        or type(room) is not int
    ):
        return None
    identity = [host, port, room, getattr(request_obj, "cache_salt", None)]
    return hashlib.sha256(
        json.dumps(identity, separators=(",", ":")).encode()
    ).hexdigest()


class EncoderAffinityRouter:
    """Rendezvous routing table over one encoder-URL snapshot, so an item lands
    on the same encoder whichever process plans it and a membership change only
    moves the items of the encoder that left."""

    def __init__(self, urls):
        self._nodes = tuple((idx, url.encode()) for idx, url in enumerate(urls))
        # Spreads items without a routing reference across requests; the
        # router is memoized per URL snapshot, so this outlives one request.
        self._fallback_cursor = itertools.count()

    @staticmethod
    @functools.lru_cache(maxsize=8)
    def for_urls(urls) -> "EncoderAffinityRouter":
        return EncoderAffinityRouter(urls)

    @staticmethod
    def _score(digest: bytes, node: bytes) -> bytes:
        return hashlib.blake2b(digest + node, digest_size=8).digest()

    def _route(self, digest: bytes) -> int:
        best_idx, best_score = 0, b""
        for idx, node in self._nodes:
            score = self._score(digest, node)
            if score > best_score:
                best_idx, best_score = idx, score
        return best_idx

    def _route_least_loaded(self, digest: bytes, counts: List[int]) -> int:
        """Highest-weight encoder among those with the fewest items so far."""
        least = min(counts)
        return max(
            (idx for idx, _ in self._nodes if counts[idx] == least),
            key=lambda idx: self._score(digest, self._nodes[idx][1]),
        )

    @staticmethod
    def _routing_digest(mm_item):
        """Routing key from the raw reference, unrelated to the encoder's
        content hash: a sampled inline payload that collides only costs
        affinity, never correctness."""
        url = mm_item.get("url")
        if isinstance(url, str):
            data = url.encode("utf-8", "surrogatepass")
        elif isinstance(url, (bytes, bytearray)):
            data = bytes(url)
        else:
            return None
        # Arbitrary; keeps hashing a large base64 payload under a millisecond.
        sample_cap = 256 * 1024
        if len(data) > 2 * sample_cap:
            digest = hashlib.blake2b(digest_size=16)
            digest.update(str(len(data)).encode())
            digest.update(data[:sample_cap])
            digest.update(data[-sample_cap:])
            return digest.digest()
        return hashlib.blake2b(data, digest_size=16).digest()

    def build_spans(self, mm_data, spread: bool = False):
        """(per-encoder totals, {modality: [[encoder_idx, count], ...]} in
        prompt order). Items without a hashable reference go round-robin.

        ``spread``: each distinct reference of a multi-item request goes to its
        highest-weight encoder among the least loaded so far, so the items of one
        request encode in parallel; repeats follow their first occurrence. Still a
        pure function of the references and the URLs, so P and D agree.
        """
        modalities = list(dict.fromkeys(mm_item.get("modality") for mm_item in mm_data))
        totals = OrderedDict()
        spans = OrderedDict()
        for modality in modalities:
            items = [
                mm_item for mm_item in mm_data if mm_item.get("modality") == modality
            ]
            counts = [0] * len(self._nodes)
            mod_spans = []
            spread_items = spread and len(items) > 1
            first_target = {}
            for mm_item in items:
                digest = self._routing_digest(mm_item)
                if digest is None:
                    idx = next(self._fallback_cursor) % len(self._nodes)
                elif not spread_items:
                    idx = self._route(digest)
                elif digest in first_target:
                    idx = first_target[digest]
                else:
                    idx = first_target[digest] = self._route_least_loaded(
                        digest, counts
                    )
                counts[idx] += 1
                if mod_spans and mod_spans[-1][0] == idx:
                    mod_spans[-1][1] += 1
                else:
                    mod_spans.append([idx, 1])
            totals[modality] = counts
            spans[modality] = mod_spans
        return totals, spans


def dispatch_parts(num_items_assigned, encoder_spans=None):
    """Canonical part enumeration shared by tokenizer /encode, scheduler meta
    waiting and /send routing: yields (modality, part_idx, encoder_idx,
    item_start, item_end). ``encoder_spans`` (affinity) takes precedence;
    otherwise parts are the legacy contiguous chunks in ascending encoder
    index order. Both sides MUST use this so part numbering never diverges."""
    parts = []
    part_idx = 0
    if encoder_spans:
        for modality, mod_spans in encoder_spans.items():
            cum = 0
            for encoder_idx, count in mod_spans:
                if count == 0:
                    continue
                parts.append((modality, part_idx, encoder_idx, cum, cum + count))
                cum += count
                part_idx += 1
    else:
        for modality, assigned_nums in num_items_assigned.items():
            cum = 0
            for encoder_idx, assigned in enumerate(assigned_nums):
                if assigned == 0:
                    continue
                parts.append((modality, part_idx, encoder_idx, cum, cum + assigned))
                cum += assigned
                part_idx += 1
    return parts


def spans_from_assignment(num_items_assigned):
    """Encoder spans enumerating exactly the parts the per-encoder counts do,
    so a part can later move to another encoder without renumbering."""
    spans = OrderedDict()
    for modality, _, encoder_idx, start, end in dispatch_parts(num_items_assigned):
        spans.setdefault(modality, []).append([encoder_idx, end - start])
    return spans


# The bootstrap health check evicts an encoder after this many consecutive
# failed probes.
_HEALTH_FAIL_THRESHOLD = 3
# Arbitrary; in-cluster connects finish in milliseconds.
_ENCODE_CONNECT_TIMEOUT_S = 10.0
# Arbitrary slack for the dispatch thread to start and write its requests.
_ROUTING_SETTLE_SLACK_S = 5.0
_CONNECT_ERRORS = (aiohttp.ClientConnectorError, aiohttp.ConnectionTimeoutError)


class UnreachableEncoders:
    """Encoders this process recently failed to connect to, by URL. Each is
    skipped for as long as the bootstrap health check may take to evict it,
    so later requests stop paying the connect timeout before it leaves the
    encoder list, and a recovered encoder rejoins within one such window."""

    def __init__(self, ttl_s: float):
        self.ttl_s = ttl_s
        self._until: Dict[str, float] = {}
        self._lock = threading.Lock()
        # Rotates the tie-break among equally loaded fallback encoders.
        self._fallback_cursor = itertools.count()

    def mark(self, url: str) -> None:
        with self._lock:
            self._until[url] = time.monotonic() + self.ttl_s

    def contains(self, url: str) -> bool:
        with self._lock:
            until = self._until.get(url)
            if until is None:
                return False
            if time.monotonic() >= until:
                del self._until[url]
                return False
            return True

    def next_fallback_offset(self) -> int:
        return next(self._fallback_cursor)


def _unreachable_ttl_s() -> float:
    interval = envs.SGLANG_ENCODER_BOOTSTRAP_HEALTH_CHECK_INTERVAL.get()
    if interval <= 0:
        # Arbitrary; no health check will evict the encoder.
        return 30.0
    # Worst case until eviction: every failing probe waits out its timeout.
    probe_timeout = envs.SGLANG_ENCODER_BOOTSTRAP_HEALTH_CHECK_TIMEOUT.get()
    return _HEALTH_FAIL_THRESHOLD * (interval + probe_timeout)


class EncodeDispatch:
    """One background /encode dispatch, shared by the tokenizer and the thread
    posting it. Until the tokenizer takes the scheduler copy of the request, a
    part whose encoder cannot be connected to moves to another encoder; the
    span and count assignment the scheduler reads is updated in place."""

    def __init__(
        self,
        num_items_assigned,
        encoder_spans,
        encode_urls: List[str],
        unreachable: UnreachableEncoders,
        *,
        reroutable: bool = True,
    ):
        self.scheduler_ready = threading.Event()
        self._num_items_assigned = num_items_assigned
        self._encoder_spans = encoder_spans
        self._encode_urls = encode_urls
        self._num_encoders = len(encode_urls)
        self._unreachable_encoders = unreachable
        self._span_of_part = {}
        part_idx = 0
        for modality, mod_spans in encoder_spans.items():
            for position, (_, count) in enumerate(mod_spans):
                if count == 0:
                    continue
                self._span_of_part[part_idx] = (modality, position)
                part_idx += 1
        self._lock = threading.Lock()
        self._unreachable = set()
        self._loop = asyncio.get_running_loop()
        self._routing_settled = asyncio.Event()
        # A transport that cannot move parts has nothing to settle; its encode
        # may itself wait on the scheduler copy (gRPC Encode returns only after
        # every prefill rank registered), so the tokenizer must not wait on it.
        self._frozen = not reroutable
        if not reroutable:
            self._routing_settled.set()

    def reroute(self, part_idx: int, encoder_idx: int) -> Optional[int]:
        """Move a part off an encoder it could not connect to; None once the
        assignment is frozen or no other encoder is left."""
        with self._lock:
            if self._frozen:
                return None
            self._unreachable.add(encoder_idx)
            self._unreachable_encoders.mark(self._encode_urls[encoder_idx])
            target = self._least_loaded_reachable()
            if target is None:
                return None
            modality, position = self._span_of_part[part_idx]
            span = self._encoder_spans[modality][position]
            span[0] = target
            totals = self._num_items_assigned[modality]
            totals[encoder_idx] -= span[1]
            totals[target] += span[1]
            return target

    def _least_loaded_reachable(self) -> Optional[int]:
        """The reachable encoder holding the fewest of this request's parts;
        ties rotate across requests so moved parts do not pile onto one."""
        candidates = [
            idx
            for idx, url in enumerate(self._encode_urls)
            if idx not in self._unreachable
            and not self._unreachable_encoders.contains(url)
        ]
        if not candidates:
            return None
        parts_on = [0] * self._num_encoders
        for mod_spans in self._encoder_spans.values():
            for encoder_idx, count in mod_spans:
                if count:
                    parts_on[encoder_idx] += 1
        offset = self._unreachable_encoders.next_fallback_offset()
        return min(
            candidates,
            key=lambda idx: (parts_on[idx], (idx - offset) % self._num_encoders),
        )

    def mark_routing_settled(self) -> None:
        """Every part is on a connected encoder or has failed; any thread."""
        try:
            self._loop.call_soon_threadsafe(self._routing_settled.set)
        except RuntimeError:
            pass  # the tokenizer loop is gone; nobody waits any more

    async def wait_for_routing(self) -> bool:
        """On the tokenizer loop: wait for the parts to settle, then freeze the
        assignment so the scheduler copy matches where the parts went."""
        # A part may try every encoder, each attempt bounded by the connect timeout.
        timeout = (
            _ENCODE_CONNECT_TIMEOUT_S * self._num_encoders + _ROUTING_SETTLE_SLACK_S
        )
        try:
            await asyncio.wait_for(self._routing_settled.wait(), timeout)
            settled = True
        except asyncio.TimeoutError:
            settled = False
        with self._lock:
            self._frozen = True
        return settled


async def _on_encode_headers_sent(_session, trace_config_ctx, _params) -> None:
    sent = trace_config_ctx.trace_request_ctx
    if sent is not None:
        sent.set()


def _encoder_media_item(mm_item: dict):
    """Keep per-media options aligned while preserving the legacy URL shape."""
    item = {
        key: value
        for key, value in mm_item.items()
        if key != "modality" and value is not None
    }
    return item["url"] if set(item) == {"url"} else item


class WaitingMMRequestBase(ABC):
    """One in-flight multimodal request on a scheduler rank, waiting for
    encoder embeddings. Owns the shared machinery: the ZMQ receive loop,
    failure handling (_fail_and_release), pool-slot lifetime, and the
    TP-consistent status. Subclasses bind the transport.
    """

    def __init__(
        self,
        rid: str,
        recv_req: TokenizedGenerateReqInput,
        mm_processor,
        encoder_urls,
        model_type,
        host_name,
        receive_count,
        embedding_pool: Optional["EmbeddingPool"] = None,
        zmq_context=None,
        embedding_port=None,
        registration_runner: Optional[_ReceiveRegistrationRunner] = None,
        requires_mm_token_modalities: bool = False,
    ):
        self.rid = rid
        self.recv_req = recv_req
        self.mm_processor = mm_processor
        self.encoder_urls = encoder_urls
        self.model_type = model_type
        self.host_name = host_name
        self.receive_count = receive_count
        self.requires_mm_token_modalities = requires_mm_token_modalities
        self.num_items_assigned = recv_req.num_items_assigned
        self.mm_encoder_spans = recv_req.mm_encoder_spans
        self.zmq_context = zmq_context or zmq.Context()
        if embedding_port is None:
            self.embedding_port, self.recv_socket = get_zmq_socket_on_host(
                self.zmq_context, zmq.PULL, host=host_name
            )
        else:
            self.embedding_port = embedding_port
            self.recv_socket = None
        logger.info(f"Waiting for input {self.embedding_port = }")
        self.recv_embedding_data = None
        # ok=1 pending=0 fail=-1
        self.status = WaitingMMRequestStatus.PENDING
        self.error_msg = None
        self.error_code = None
        self.start_time = time.time()
        # Optional GPU pool bounding received embeddings (zmq_to_scheduler):
        # _try_recv_mm_data stages parts into one slot, staying PENDING while
        # the pool is full.
        self.embedding_pool = embedding_pool
        self.embeddings_buffer = None
        self._pool_slot_id: Optional[int] = None
        # Retained CPU staged byte spans (offset, end, u8_view) for CPU BLAKE3
        # hashing during _finish_assemble, and zero-copy ZMQ frame refs.
        self._cpu_staged_parts: Optional[List[Tuple[int, int, torch.Tensor]]] = None
        self._zmq_frame_refs: Optional[List[Any]] = None
        # Success-path finalizer handle so abort can release the slot early.
        self._mm_finalizer: Optional[weakref.finalize] = None
        self._pool_full_warned = False
        self.registration_runner = registration_runner
        self.registration_future = None
        self.registration_error = None
        self.registration_lock = threading.Lock()

    @abstractmethod
    def send_encode_request(self) -> None:
        """Kick off the transport-specific encode / receive flow."""

    def _try_recv_mm_data(self):
        if self.status != WaitingMMRequestStatus.PENDING:
            return

        with self.registration_lock:
            registration_error, self.registration_error = (
                self.registration_error,
                None,
            )
        if registration_error is not None:
            self._fail_and_release(*registration_error)
            return

        # A complete request can remain pending while the GPU pool is full.
        # Retry assembly on every scheduler tick, including shared-socket mode.
        if self.recv_embedding_data is not None and self.recv_embedding_data.ready:
            if self._assemble_mm_inputs_from_embeddings():
                self.close_recv_socket()
            return

        if self.recv_socket is None:
            return

        while self.recv_embedding_data is None or not self.recv_embedding_data.ready:
            try:
                parts = self.recv_socket.recv_multipart(flags=zmq.NOBLOCK, copy=False)
            except zmq.Again:
                # No data available yet, wait a bit and retry
                return
            except zmq.ZMQError:
                # Socket closed by another path (e.g. the RDMA receive thread
                # after an encoder error); status is already terminal.
                return
            self.consume_parts(parts)
            if self.status != WaitingMMRequestStatus.PENDING:
                return

    def consume_parts(self, parts) -> None:
        """Consume one message from either a per-request or shared ZMQ socket."""
        if self.status != WaitingMMRequestStatus.PENDING:
            return

        try:
            recv_obj: EmbeddingData = safe_pickle_loads(parts[0])
            if not self._is_valid_embedding_part(recv_obj):
                return
            if getattr(recv_obj, "error_msg", None) is not None:
                logger.warning(
                    f"Received error signal from encoder for {self.rid}: "
                    f"{recv_obj.error_msg} {recv_obj.error_code = }"
                )
                self._fail_and_release(recv_obj.error_msg, recv_obj.error_code)
                return
            # ZMQ materializes frame 1; RDMA already wrote the registered buffer.
            self._extract_embedding_from_buffer(recv_obj, parts)
            self.recv_embedding_data = _aggregate_embedding_part(
                self.recv_embedding_data, recv_obj, self.model_type
            )
            if self.recv_embedding_data.ready and self.recv_req.time_stats is not None:
                # Req copies this into SchedulerReqTimeStats via new_from_obj.
                self.recv_req.time_stats.mm_embedding_ready_time = time.perf_counter()
        except Exception as e:
            # A malformed message must fail this request, not the scheduler loop.
            logger.exception("Failed to decode embedding message for rid=%s", self.rid)
            self._fail_and_release(f"Failed to decode embedding message: {e}")
            return

        if (
            self.recv_embedding_data.ready
            and self._assemble_mm_inputs_from_embeddings()
        ):
            self.close_recv_socket()

    def close_recv_socket(self) -> None:
        if self.recv_socket is not None:
            self.recv_socket.close()
            self.recv_socket = None

    def _fail_and_release(self, error_msg, error_code=None) -> None:
        """Terminal failure: record the error, free buffers, close the socket."""
        self.error_msg = error_msg
        self.error_code = error_code
        self.status = WaitingMMRequestStatus.FAIL
        self.release_resources()
        self.close_recv_socket()

    def _is_valid_embedding_part(self, recv_obj) -> bool:
        """Check for and drop stale or out-of-sync payloads; normalize the part req_id to the original rid."""
        return _embedding_part_matches_request(
            recv_obj, _encoder_request_id(self.recv_req)
        )

    @abstractmethod
    def _extract_embedding_from_buffer(self, recv_obj, parts) -> None:
        """Materialize ``recv_obj.embedding`` from one received part message."""

    @abstractmethod
    def _prepare_embedding_buffer(self) -> bool:
        """Make ``embeddings_buffer`` ready for assembly, or leave it None
        for the CPU-concat path. False = not ready yet, stay PENDING."""

    def _view_dtype(self):
        """dtype of the bytes in ``embeddings_buffer``."""
        return self.recv_embedding_data.dtype

    def _clear_cpu_parts(self) -> None:
        """Release retained CPU embedding parts and zero-copy ZMQ frame refs."""
        self._cpu_staged_parts = None
        self._zmq_frame_refs = None
        recv_data = getattr(self, "recv_embedding_data", None)
        if recv_data is not None:
            parts = getattr(recv_data, "embedding_list", None)
            if isinstance(parts, list):
                for i in range(len(parts)):
                    parts[i] = None
            if getattr(recv_data, "embedding", None) is not None:
                recv_data.embedding = None

    def _make_cpu_embedding_resolver(
        self,
    ) -> Optional[Callable[[Any], Optional[torch.Tensor]]]:
        cpu_parts = getattr(self, "_cpu_staged_parts", None)
        gpu_buffer = getattr(self, "embeddings_buffer", None)
        if cpu_parts is None or gpu_buffer is None:
            return None

        def _resolve(item) -> Optional[torch.Tensor]:
            if item.feature is not None:
                return None
            return _extract_cpu_staged_embedding(
                item.precomputed_embeddings, gpu_buffer, cpu_parts
            )

        return _resolve

    def _assemble_mm_inputs_from_embeddings(self) -> bool:
        """Assemble mm_inputs from the received embeddings and mark
        SUCCESS/FAIL. Failures are caught so they still reach the TP-wide
        status all-reduce.

        Returns True when done so the caller closes the recv socket; False
        when the buffer is not ready yet (stay PENDING, retry next tick) or
        the request can never fit the pool (already FAILed, socket closed).
        """
        prepared = False
        try:
            if not self._prepare_embedding_buffer():
                return False
            prepared = True
            if self.embeddings_buffer is not None:
                # Zero-copy per-modality views into the GPU buffer; slot
                # lifetime is bound to mm_inputs GC in _finish_assemble.
                recv_embedding = _view_pool_buffer_by_modality(
                    self.embeddings_buffer,
                    self.recv_embedding_data,
                    self._view_dtype(),
                )
            else:
                recv_embedding = self.recv_embedding_data.get_embedding(is_concat=True)
            self._finish_assemble(recv_embedding)
            # Releases whatever is still attached: no-op once the slot was
            # detached; RDMA's override also deregisters non-pool buffers.
            self._cleanup_gpu_buffer()
        except Exception as e:
            self._fail_assemble(e)
        finally:
            if prepared:
                self._clear_cpu_parts()
        return True

    def _finish_assemble(self, recv_embedding) -> None:
        """Build validated mm data, bind its pool slot, then publish it."""
        mm_inputs = self.mm_processor.get_validated_mm_data(
            _select_mm_processor_prompt(self.recv_req, self.mm_processor),
            recv_embedding,
            **self.recv_embedding_data.get_mm_extra_meta(),
        )
        mm_routing_labels = getattr(self.recv_req, "mm_routing_labels", None)
        if mm_routing_labels:
            attach_mm_routing_labels(
                mm_inputs.mm_items,
                mm_routing_labels,
            )
        cpu_embedding_resolver = self._make_cpu_embedding_resolver()
        if cpu_embedding_resolver is not None and getattr(
            mm_inputs, "mm_items", None
        ):
            _assign_cpu_identities(mm_inputs.mm_items, cpu_embedding_resolver)
        input_ids = mm_inputs.input_ids
        if self._pool_slot_id is not None and self.embedding_pool is not None:
            # Bind the slot to the scheduler's final owner: bound to this
            # temporary processor output, its finalizer freed the slot under
            # the live tensor views once the scheduler replaced the output.
            mm_inputs = MultimodalInputs.from_processor_output(
                mm_inputs,
                requires_mm_token_modalities=self.requires_mm_token_modalities,
            )
        self._bind_pool_slot_to_mm_inputs(mm_inputs)
        # Registration can FAIL during get_mm_data; don't flip it to SUCCESS.
        if self.status != WaitingMMRequestStatus.PENDING:
            return
        self.recv_req.mm_inputs = mm_inputs
        self.recv_req.input_ids = array("q", input_ids)
        self.status = WaitingMMRequestStatus.SUCCESS

    def _fail_assemble(self, e: Exception) -> None:
        logger.exception("Failed to assemble multimodal inputs for rid=%s", self.rid)
        self._fail_and_release(f"Failed to assemble multimodal inputs: {e}")

    def _bind_pool_slot_to_mm_inputs(self, mm_inputs) -> bool:
        """Bind pool-slot release to mm_inputs GC. Returns True if bound."""
        if (
            mm_inputs is None
            or self._pool_slot_id is None
            or self.embedding_pool is None
        ):
            return False
        # Keep the handle so abort can release the slot immediately.
        self._mm_finalizer = self.embedding_pool.release_on_gc(
            mm_inputs, self._pool_slot_id
        )
        _mark_keep_device_embedding(mm_inputs)
        # Detach so _cleanup_gpu_buffer no-ops; finalize now owns release.
        self._pool_slot_id = None
        self.embeddings_buffer = None
        return True

    def _cleanup_gpu_buffer(self):
        if self._pool_slot_id is not None and self.embedding_pool is not None:
            self.embedding_pool.release(self._pool_slot_id)
            self._pool_slot_id = None
        self.embeddings_buffer = None
        self._clear_cpu_parts()

    def release_resources(self):
        """Free pool/GPU resources on abort/fail/timeout. Idempotent."""
        registration_future, self.registration_future = (
            self.registration_future,
            None,
        )
        if registration_future is not None and not registration_future.done():
            registration_future.cancel()
        self._cleanup_gpu_buffer()
        self._clear_cpu_parts()
        finalizer, self._mm_finalizer = self._mm_finalizer, None
        if finalizer is not None:
            finalizer()  # at-most-once; a later GC call becomes a no-op


# A failed connect sent nothing, so re-posting cannot deliver a request twice.
_CONNECT_ATTEMPTS = 3
# A pooled connection the encoder closed (aiohttp retries that only for idempotent
# methods) can deliver the post twice; only /scheduler_receive_url's destination
# set absorbs that.
_RECEIVE_URL_RETRIED_ERRORS = (
    aiohttp.ClientOSError,  # Includes ClientConnectorError.
    aiohttp.ServerDisconnectedError,
    ConnectionResetError,
)
# Arbitrary; in-cluster connects finish in milliseconds.
_CONNECT_BACKOFF_S = 0.2


async def _post_retrying_connect(
    session, url, *, retried=aiohttp.ClientConnectorError, **kwargs
) -> aiohttp.ClientResponse:
    attempts = _CONNECT_ATTEMPTS if dsv41_sm90_on("epd") else 1
    for attempt in range(1, attempts + 1):
        try:
            return await session.post(url, **kwargs)
        except retried as e:
            if attempt == attempts:
                raise
            logger.warning(
                f"Post to {url} failed ({e!r}); retry {attempt}/{attempts - 1}"
            )
            await asyncio.sleep(_CONNECT_BACKOFF_S * attempt)


class _EncoderRegistrationError(RuntimeError):
    """Non-2xx response from encoder /scheduler_receive_url carrying its HTTP status."""

    def __init__(self, message: str, *, status_code: int):
        super().__init__(message)
        self.message = message
        self.status_code = int(status_code)
        self.status = int(status_code)


async def _post_receive_url(session, url, payload) -> str:
    async with await _post_retrying_connect(
        session, url, retried=_RECEIVE_URL_RETRIED_ERRORS, json=payload
    ) as response:
        status = getattr(response, "status", None)
        if status is not None and int(status) >= 400:
            detail = None
            if hasattr(response, "json"):
                try:
                    body = await response.json()
                    if isinstance(body, dict):
                        detail = body.get("message")
                except Exception:
                    detail = None
            if not detail and hasattr(response, "text"):
                try:
                    detail = await response.text()
                except Exception:
                    detail = None
            raise _EncoderRegistrationError(
                detail or f"HTTP {status}",
                status_code=int(status),
            )
        response.raise_for_status()
        return await response.text()


# For zmq_to_scheduler: embedding parts arrive as ZMQ payload frames and
# are optionally staged into the GPU EmbeddingPool.
class WaitingZmqRequest(WaitingMMRequestBase):
    def _start_registration(self, coroutine) -> None:
        if self.registration_runner is None:
            coroutine.close()
            self._fail_and_release(
                "Encoder receive registration runner is unavailable",
                int(HTTPStatus.INTERNAL_SERVER_ERROR),
            )
            return

        self.registration_future = self.registration_runner.submit(coroutine)
        self.registration_future.add_done_callback(self._on_registration_done)

    def _on_registration_done(self, future) -> None:
        # The Future retains this bound callback and would keep pool owners alive.
        self.registration_future = None
        if future.cancelled():
            return
        error = future.exception()
        if error is None:
            return
        logger.error(
            "Failed to register encoder receive URL for rid=%s: %s",
            self.rid,
            error,
            exc_info=error,
        )
        if isinstance(error, _EncoderRegistrationError):
            error_msg = error.message
        else:
            error_msg = f"Failed to register receive URL with encoder: {error}"
        error_code = int(_encoder_failure_status(error, HTTPStatus.BAD_GATEWAY))
        with self.registration_lock:
            self.registration_error = (error_msg, error_code)

    def send_encode_request(self):
        async def _send_single_request(session, url, payload):
            try:
                return await _post_receive_url(session, url, payload)
            except Exception as e:
                logger.error(f"Failed to send request to {url}: {e}")
                raise

        async def send_embedding_port(req_id, receive_count, host_name, embedding_port):
            async with _encoder_client_sessions.session(
                aiohttp.ClientTimeout(total=envs.SGLANG_ENCODER_HTTP_TIMEOUT.get())
            ) as session:
                tasks = []
                logger.info(f"{self.num_items_assigned = } ")

                for modality, part_idx, encoder_idx, _, _ in dispatch_parts(
                    self.num_items_assigned, self.mm_encoder_spans
                ):
                    part_req_id = create_part_req_id(req_id, part_idx)
                    encoder_url = self.encoder_urls[encoder_idx]
                    target_url = f"{encoder_url}/scheduler_receive_url"
                    payload = {
                        "req_id": part_req_id,
                        "receive_count": receive_count,
                        "receive_url": NetworkAddress(
                            host_name, embedding_port
                        ).to_host_port_str(),
                        "modality": modality.name,
                        "bootstrap_room": self.recv_req.bootstrap_room,
                    }
                    logger.info(
                        f"Preparing to send to {target_url} with part_req_id={part_req_id}"
                    )
                    task = _send_single_request(session, target_url, payload)
                    tasks.append(task)

                if not tasks:
                    logger.info("No tasks to send.")
                    return
                logger.info(f"Concurrently sending {len(tasks)} requests...")
                results = await asyncio.gather(*tasks, return_exceptions=True)

                for i, result in enumerate(results):
                    if isinstance(result, asyncio.TimeoutError):
                        timeout_val = envs.SGLANG_ENCODER_HTTP_TIMEOUT.get()
                        logger.error(
                            f"Request {i} to encoder /scheduler_receive_url timed out "
                            f"({timeout_val}s) for req_id={req_id}"
                        )
                    elif isinstance(result, Exception):
                        logger.error(
                            f"Request {i} to encoder /scheduler_receive_url failed for "
                            f"req_id={req_id}: {result}",
                            exc_info=result,
                        )
                    else:
                        logger.debug(f"Request {i} succeeded.")
                failed = [r for r in results if isinstance(r, BaseException)]
                if failed:
                    raise failed[0]

        self._start_registration(
            send_embedding_port(
                _encoder_request_id(self.recv_req),
                self.receive_count,
                self.host_name,
                self.embedding_port,
            )
        )

    def _extract_embedding_from_buffer(self, recv_obj, parts) -> None:
        """ZMQ transport carries the embedding bytes as frame 1. Clone by
        default, or wrap zero-copy when SGLANG_OPT_DSV41_ENCODER_ZEROCOPY_ZMQ
        is enabled while keeping the ZMQ frame alive until staging/cleanup."""
        frame = parts[1]
        buffer = frame.buffer if hasattr(frame, "buffer") else frame
        if envs.SGLANG_OPT_DSV41_ENCODER_ZEROCOPY_ZMQ.get() and (
            hasattr(frame, "buffer")
            or isinstance(frame, (bytes, bytearray, memoryview))
        ):
            with warnings.catch_warnings():
                warnings.filterwarnings(
                    "ignore",
                    message="The given buffer is not writable",
                    category=UserWarning,
                )
                recv_obj.embedding = torch.frombuffer(
                    buffer, dtype=recv_obj.dtype
                ).reshape(recv_obj.shape)
            recv_obj._zmq_frame_ref = frame
            frame_refs = getattr(self, "_zmq_frame_refs", None)
            if frame_refs is None:
                frame_refs = []
                self._zmq_frame_refs = frame_refs
            frame_refs.append(frame)
        else:
            recv_obj.embedding = (
                torch.frombuffer(buffer, dtype=recv_obj.dtype)
                .reshape(recv_obj.shape)
                .clone()
            )

    def _prepare_embedding_buffer(self) -> bool:
        """Stage the CPU parts into the GPU pool when one is configured;
        without a pool the CPU-concat path is used (buffer stays None)."""
        if self.embedding_pool is None:
            return True
        return self._try_stage_into_pool()

    def _try_stage_into_pool(self) -> bool:
        """Copy the received parts into one pooled GPU slot, packed in part
        order (modality-contiguous by construction, see _extract_url_data —
        _view_pool_buffer_by_modality asserts this).

        Returns True once ``self.embeddings_buffer`` views the slot; False
        when the pool is currently full (retry next tick) or the request can
        never fit (marked FAIL, socket closed).
        """
        if self.embeddings_buffer is not None:
            return True
        parts = self.recv_embedding_data.embedding_list
        total_bytes = sum(p.nbytes for p in parts if p is not None)
        if total_bytes > self.embedding_pool.size_bytes:
            error_msg = (
                f"EmbeddingPool cannot fit {total_bytes // (1024 * 1024)}MB "
                f"(pool is {self.embedding_pool.size_bytes // (1024 * 1024)}MB). "
                f"Raise SGLANG_EMBEDDING_POOL_SIZE_MB."
            )
            logger.error(f"{error_msg} rid={self.rid}")
            self._fail_and_release(error_msg)
            return False
        non_none_parts = [p for p in parts if p is not None]
        staged = self.embedding_pool.try_stage(non_none_parts)
        if staged is None:
            if not self._pool_full_warned:
                logger.warning(
                    f"EmbeddingPool full; rid={self.rid} pending for "
                    f"{total_bytes // (1024 * 1024)}MB. Raise "
                    f"SGLANG_EMBEDDING_POOL_SIZE_MB if this is frequent."
                )
                self._pool_full_warned = True
            return False
        self.embeddings_buffer, self._pool_slot_id = staged
        if envs.SGLANG_OPT_DSV41_ENCODER_CPU_MM_HASH.get() and all(
            isinstance(p, torch.Tensor) and not p.is_cuda for p in non_none_parts
        ):
            # Retain CPU raw-byte spans matching try_stage packing order so
            # _finish_assemble computes BLAKE3 identities on CPU without
            # stalling schedule_stream behind gpu_tensors_blake3().cpu().
            # Released in _assemble_mm_inputs_from_embeddings finally / cleanup.
            cpu_spans: List[Tuple[int, int, torch.Tensor]] = []
            offset = 0
            for part in non_none_parts:
                nbytes = part.nbytes
                if nbytes > 0:
                    u8 = part.detach().contiguous().reshape(-1).view(torch.uint8)
                    cpu_spans.append((offset, offset + nbytes, u8))
                    offset += nbytes
            self._cpu_staged_parts = cpu_spans
        else:
            # Drop the CPU clones (and any zero-copy frame refs) now that they
            # live in the pool.
            self._clear_cpu_parts()
        return True


class WaitingZmqRequestGrpc(WaitingZmqRequest):
    def send_encode_request(self):
        async def send_embedding_port(req_id, receive_count, host_name, embedding_port):
            tasks = []
            # gRPC image-only: flatten modality dict to flat list
            assigned = list(self.num_items_assigned.values())[0]
            logger.info(f"num_items_assigned={assigned}")

            for idx, assigned_num in enumerate(assigned):
                if assigned_num == 0:
                    continue
                encoder_url = self.encoder_urls[idx]
                receive_url = NetworkAddress(
                    host_name, embedding_port
                ).to_host_port_str()
                target_url = f"{encoder_url}/SchedulerReceiveUrl"
                logger.info(f"Preparing to send to {target_url}")
                tasks.append(
                    _grpc_scheduler_receive_url(
                        _grpc_target(encoder_url),
                        req_id,
                        receive_url,
                        receive_count,
                    )
                )

            if not tasks:
                logger.info("No tasks to send.")
                return
            logger.info(f"Concurrently sending {len(tasks)} requests...")
            results = await asyncio.gather(*tasks, return_exceptions=True)

            for i, result in enumerate(results):
                if isinstance(result, Exception):
                    logger.error(f"Request {i} failed: {result}")
                else:
                    logger.debug(f"Request {i} succeeded.")
            failed = [r for r in results if isinstance(r, BaseException)]
            if failed:
                raise failed[0]

        self._start_registration(
            send_embedding_port(
                _encoder_request_id(self.recv_req),
                self.receive_count,
                self.host_name,
                self.embedding_port,
            )
        )


class WaitingRDMARequest(WaitingMMRequestBase):
    def __init__(
        self,
        rid,
        recv_req,
        mm_processor,
        encoder_urls,
        host_name,
        receive_count,
        zmq_context,
        embeddings_engine,
        dtype,
        *,
        device_type: str,
        gpu_id=0,
        model_type: Optional[str] = None,
        embedding_pool=None,
        embedding_port=None,
        requires_mm_token_modalities: bool = False,
    ):
        super().__init__(
            rid=rid,
            recv_req=recv_req,
            mm_processor=mm_processor,
            encoder_urls=encoder_urls,
            model_type=model_type,
            host_name=host_name,
            receive_count=receive_count,
            embedding_pool=embedding_pool,
            zmq_context=zmq_context,
            embedding_port=embedding_port,
            requires_mm_token_modalities=requires_mm_token_modalities,
        )
        self.embeddings_engine = embeddings_engine
        self.dtype = dtype
        self.device_type = device_type
        self.gpu_id = gpu_id
        # The receive thread owns the buffer while _receive_running; once
        # _terminal latches, it releases the buffer itself on exit so the
        # scheduler thread never has to wait on it.
        self._buffer_lock = threading.Lock()
        self._terminal = False
        self._receive_running = False
        self._receive_error = None
        self._receive_error_lock = threading.Lock()
        # Set while the metadata pull may be cancelled; guarded by _buffer_lock.
        self._cancel_meta_pull: Optional[Callable[[], None]] = None

    def send_encode_request(self):
        # Base-class hook. The tokenizer owns /encode, so this rank only pulls
        # sizes and drives the RDMA receive.
        self._receive_running = True
        threading.Thread(target=self._run_receive_in_thread, daemon=True).start()

    def _run_receive_in_thread(self):
        try:
            asyncio.run(self._pull_meta_and_receive_embedding())
        except asyncio.CancelledError:
            logger.info(
                "Stopped the encoder metadata pull of terminal rid=%s", self.rid
            )
        except Exception as e:
            logger.error(f"RDMA receive failed for rid={self.rid}: {e}")
            self._record_receive_error(str(e))
        finally:
            with self._buffer_lock:
                self._receive_running = False
                if self._terminal:
                    self._release_buffer_locked()

    async def _pull_meta_until_terminal(self, session, encode_requests):
        """The metadata pull, which the encoder holds until the part publishes
        (up to its request timeout), is the one receive step a terminal request
        cancels: no landing slot is held yet and no RDMA write can target it."""
        loop = asyncio.get_running_loop()
        task = asyncio.current_task()
        pulling = [True]

        def cancel_if_pulling():
            if pulling[0]:
                task.cancel()

        with self._buffer_lock:
            if self._terminal:
                raise asyncio.CancelledError
            self._cancel_meta_pull = lambda: loop.call_soon_threadsafe(
                cancel_if_pulling
            )
        try:
            return await asyncio.gather(
                *(
                    _post_retrying_connect(
                        session,
                        f"{self.encoder_urls[r['encoder_idx']]}"
                        "/scheduler_receive_meta_data",
                        json={"req_id": r["req_id"], "part_idx": r["part_idx"]},
                    )
                    for r in encode_requests
                ),
                return_exceptions=True,
            )
        finally:
            pulling[0] = False
            with self._buffer_lock:
                self._cancel_meta_pull = None

    def _record_receive_error(self, error_msg, error_code=None) -> None:
        """Pass a worker-thread failure to the scheduler thread."""
        with self._receive_error_lock:
            self._receive_error = (error_msg, error_code)

    def _try_recv_mm_data(self):
        with self._receive_error_lock:
            receive_error, self._receive_error = self._receive_error, None
        if receive_error is not None:
            self._fail_and_release(*receive_error)
            return
        super()._try_recv_mm_data()

    async def _check_encoder_responses(self, responses, endpoint: str) -> bool:
        """Record network failures for the scheduler thread to consume."""
        error = await _extract_encoder_error(responses, endpoint, f"rid={self.rid}")
        if error is None:
            return True
        self._record_receive_error(*error)
        return False

    async def _pull_meta_and_receive_embedding(self):
        """Pull per-part sizes, allocate the landing buffer, then drive /send.

        The tokenizer owns /encode; part_idx numbering matches it because both
        derive it from the assignment frozen onto the request.
        """
        encode_requests = [
            {
                "encoder_idx": encoder_idx,
                "part_idx": part_idx,
                "req_id": create_part_req_id(
                    _encoder_request_id(self.recv_req), part_idx
                ),
            }
            for _, part_idx, encoder_idx, _, _ in dispatch_parts(
                self.num_items_assigned, self.mm_encoder_spans
            )
        ]
        total_num_parts = len(encode_requests)

        session_kwargs = {
            "timeout": aiohttp.ClientTimeout(
                total=envs.SGLANG_ENCODER_HTTP_TIMEOUT.get()
            )
        }
        if dsv41_sm90_on("epd"):
            # A pool wait can outlive the encoder's idle connection timeout.
            session_kwargs["connector"] = aiohttp.TCPConnector(force_close=True)
        async with aiohttp.ClientSession(**session_kwargs) as session:
            # Phase 1: pull per-part sizes, blocking until the encode publishes.
            responses = await self._pull_meta_until_terminal(session, encode_requests)
            if not await self._check_encoder_responses(
                responses, "/scheduler_receive_meta_data"
            ):
                return
            response_json_list = [await r.json() for r in responses]

            # Sort by part_idx
            embedding_sizes, response_sorted, total_bytes = (
                _sort_responses_and_compute_total_bytes(
                    response_json_list, total_num_parts
                )
            )

            # Phase 2: Pre-allocate GPU landing buffer.
            # Prefer the pre-registered persistent pool when available; this avoids
            # per-request register/deregister and keeps the encoder's openSegment
            if total_bytes > 0:
                if self.embedding_pool is not None:
                    alloc_result = await asyncio.to_thread(
                        self.embedding_pool.alloc, total_bytes
                    )
                    if alloc_result is None:
                        # Oversize or alloc timeout — fatal for this request.
                        self._record_receive_error(
                            f"EmbeddingPool could not allocate "
                            f"{total_bytes // (1024 * 1024)}MB (oversize or "
                            f"timeout). Raise SGLANG_EMBEDDING_POOL_SIZE_MB."
                        )
                        return
                    pool_view, buffer_address, slot_id = alloc_result
                    with self._buffer_lock:
                        self.embeddings_buffer = pool_view
                        self._pool_slot_id = slot_id
                    logger.info(
                        f"Pool-allocated Mooncake GPU landing buffer: "
                        f"rid={self.rid}, size={total_bytes}, "
                        f"addr={buffer_address}, slot={slot_id}"
                    )
                else:
                    gpu_buffer = torch.empty(
                        total_bytes,
                        dtype=torch.uint8,
                        device=f"{self.device_type}:{self.gpu_id}",
                    )
                    self.embeddings_engine.register(
                        gpu_buffer.data_ptr(), gpu_buffer.nbytes
                    )
                    buffer_address = gpu_buffer.data_ptr()
                    with self._buffer_lock:
                        self.embeddings_buffer = gpu_buffer
                    logger.info(
                        f"Per-request registered Mooncake GPU landing buffer "
                        f"(pool disabled): rid={self.rid}, size={total_bytes}, "
                        f"addr={buffer_address}"
                    )
            else:
                self.embeddings_buffer = None
                buffer_address = 0

            # Abort/timeout may have latched _terminal; don't start RDMA into
            # a buffer that will be released when this thread exits.
            with self._buffer_lock:
                if self._terminal:
                    return

            # Phase 2 cont: POST /send. Metadata carries no routing, so the
            # shard comes from our own part map.
            encoder_idx_by_part = {
                r["part_idx"]: r["encoder_idx"] for r in encode_requests
            }
            offset = 0
            send_tasks = []
            for idx in range(total_num_parts):
                rj = response_sorted[idx]
                rj.update(
                    {
                        "prefill_host": self.host_name,
                        "embedding_port": self.embedding_port,
                        "session_id": self.embeddings_engine.session_id,
                        "buffer_address": offset + buffer_address,
                        # Frees the embedding once all of us have taken it.
                        "receive_count": self.receive_count,
                    }
                )
                send_tasks.append(
                    _post_retrying_connect(
                        session,
                        f"{self.encoder_urls[encoder_idx_by_part[idx]]}/send",
                        json=rj,
                    )
                )
                offset += embedding_sizes[idx]

            # Phase 3: Wait for RDMA transfers to complete
            send_responses = await asyncio.gather(*send_tasks, return_exceptions=True)
            if not await self._check_encoder_responses(send_responses, "/send"):
                return
            logger.info(f"RDMA transfers completed for rid={self.rid}")

    def _extract_embedding_from_buffer(self, recv_obj, parts) -> None:
        # The embedding already landed in the pre-registered GPU buffer via
        # RDMA; the completion message carries no payload, so
        # recv_obj.embedding stays None.
        pass

    def _prepare_embedding_buffer(self) -> bool:
        # The receive thread already landed the embedding via RDMA (or left
        # the buffer None for the zero-byte case).
        return True

    def _view_dtype(self):
        # The encoder wrote its own dtype into the buffer; the model dtype is
        # only a fallback for parts that carry none.
        wire_dtype = self.recv_embedding_data.dtype
        return self.dtype if wire_dtype is None else wire_dtype

    def _cleanup_gpu_buffer(self):
        """Latch _terminal and release the GPU buffer. While the receive
        thread runs it owns the buffer (RDMA may be in flight), so release
        is deferred to its exit hook instead of blocking here. Idempotent."""
        with self._buffer_lock:
            self._terminal = True
            if self._cancel_meta_pull is not None:
                self._cancel_meta_pull()
                self._cancel_meta_pull = None
            if not self._receive_running:
                self._release_buffer_locked()

    def _release_buffer_locked(self):
        """Caller must hold _buffer_lock."""
        if self.embeddings_buffer is None:
            return
        if self._pool_slot_id is not None:
            # Pool-backed: the backing tensor stays registered; just free the slot.
            self.embedding_pool.release(self._pool_slot_id)
            self._pool_slot_id = None
        else:
            try:
                self.embeddings_engine.deregister(self.embeddings_buffer.data_ptr())
            except Exception:
                logger.exception("Failed to deregister GPU buffer for rid=%s", self.rid)
        self.embeddings_buffer = None


def _encoder_failure_status(exc, default):
    """Preserve standard encoder statuses and classify transport failures."""
    status = getattr(exc, "status", None) or getattr(exc, "code", None)
    if status == 499:
        return HTTPStatus.BAD_REQUEST
    try:
        status = HTTPStatus(status)
    except (TypeError, ValueError):
        pass
    else:
        if 400 <= status < 600:
            return status
    if isinstance(exc, asyncio.TimeoutError):
        return HTTPStatus.GATEWAY_TIMEOUT
    if isinstance(exc, (aiohttp.ClientError, OSError)):
        return HTTPStatus.BAD_GATEWAY
    return default


async def _extract_encoder_error(responses, endpoint, context, encode_requests=None):
    """Return the first ``(message, status)`` error, or None.

    Pure check — logs each error but has no other side effects; the caller
    decides how to react. ``encode_requests`` optionally enriches each log
    line with the matching request's encoder label.
    """
    for i, resp in enumerate(responses):
        ctx = context
        if encode_requests is not None:
            label = encode_requests[i].get(
                "encoder_url", f"idx={encode_requests[i].get('encoder_idx')}"
            )
            ctx = f"{context}, encoder={label}"
        if isinstance(resp, asyncio.TimeoutError):
            timeout_val = envs.SGLANG_ENCODER_HTTP_TIMEOUT.get()
            logger.error(
                f"Encoder {endpoint} timeout ({timeout_val}s) for {ctx} (request {i})"
            )
            return (
                f"Encoder {endpoint} timeout ({timeout_val}s)",
                int(HTTPStatus.GATEWAY_TIMEOUT),
            )
        if isinstance(resp, Exception):
            logger.error(
                f"Encoder {endpoint} failed for {ctx} (request {i}): {resp}",
                exc_info=resp,
            )
            return str(resp), int(_encoder_failure_status(resp, HTTPStatus.BAD_GATEWAY))
        if resp.status != 200:
            try:
                err = await resp.json()
                msg = err.get("message", "Unknown error")
            except Exception:
                msg = await resp.text()
            logger.error(f"Encoder {endpoint} returned error {resp.status}: {msg}")
            return msg, int(_encoder_failure_status(resp, HTTPStatus.BAD_GATEWAY))
    return None


def _sort_responses_and_compute_total_bytes(response_json_list, total_num_parts):
    """Sort responses by part_idx and compute total embedding bytes."""
    embedding_sizes = [None] * total_num_parts
    response_sorted = [None] * total_num_parts
    for rj in response_json_list:
        idx = rj["part_idx"]
        embedding_sizes[idx] = rj["embedding_size"]
        response_sorted[idx] = rj
    total_bytes = sum(s for s in embedding_sizes if s is not None)
    return embedding_sizes, response_sorted, total_bytes


class EmbeddingPool:
    """Persistent GPU buffer pool for received multimodal embeddings.

    Allocator: first-fit on a free-segment list with 256-byte alignment.
    `alloc()` blocks on a Condition when the pool is full and resumes once
    a peer `release()`s a slot; `try_alloc()` is the non-blocking variant
    for callers that re-poll (the zmq_to_scheduler tick). Each successful
    alloc returns a slot_id that must be passed back to release() when the
    consumer is done with the buffer. With `engine` set (mooncake), the
    buffer is registered once so encoder RDMA writes land in pool slots.
    """

    _ALIGN = 256
    _MAX_PINNED_STAGING_BUFFERS = 4
    _MAX_PINNED_STAGING_BUFFERS_OPT = 8
    _MAX_PINNED_STAGING_BYTES = 128 * 1024 * 1024
    _PINNED_STAGING_GRANULARITY = 1024 * 1024

    def _max_pinned_staging_buffers(self) -> int:
        if envs.SGLANG_OPT_DSV41_ENCODER_CPU_MM_HASH.get():
            return max(
                self._MAX_PINNED_STAGING_BUFFERS,
                self._MAX_PINNED_STAGING_BUFFERS_OPT,
            )
        return self._MAX_PINNED_STAGING_BUFFERS

    def __init__(self, *, device_type: str, gpu_id: int, size_bytes: int, engine=None):
        self.gpu_id = gpu_id
        self.size_bytes = size_bytes
        self.buffer = torch.empty(
            size_bytes, dtype=torch.uint8, device=f"{device_type}:{gpu_id}"
        )
        self.base = self.buffer.data_ptr()
        self.engine = engine
        if engine is not None:
            engine.register(self.base, self.buffer.nbytes)
        self._segments_free: List[Tuple[int, int]] = [(0, size_bytes)]
        self._inflight: Dict[int, Tuple[int, int]] = {}
        self._next_slot_id = 0
        self._total_inflight = 0
        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        # Lazy ring of (pinned_uint8_buf, copy_done_event) for async H2D staging
        # so try_stage avoids synchronous pageable H2D stalls on schedule_stream
        # while keeping the pinned source alive until its DMA completes.
        self._pinned_staging: List[Tuple[torch.Tensor, Optional[Any]]] = []
        self._pinned_staging_inflight = 0
        self._pinned_staging_cap_bytes = min(
            size_bytes, self._MAX_PINNED_STAGING_BYTES
        )
        logger.info(
            f"EmbeddingPool allocated: gpu={gpu_id}, "
            f"size={size_bytes // (1024 * 1024)}MB, base=0x{self.base:x}, "
            f"rdma_registered={engine is not None}"
        )

    def try_alloc(self, nbytes: int) -> Optional[Tuple[torch.Tensor, int, int]]:
        """Non-blocking alloc: ``(tensor_view, gpu_addr, slot_id)``, or
        ``None`` when the pool is currently full (oversize requests also get
        ``None`` — callers detect those via ``size_bytes``)."""
        aligned = (nbytes + self._ALIGN - 1) & ~(self._ALIGN - 1)
        with self._lock:
            return self._try_alloc_locked(nbytes, aligned)

    def _stage_parts_cuda_async(
        self,
        slot_view: torch.Tensor,
        parts: List[torch.Tensor],
        total_bytes: int,
    ) -> bool:
        """Stage CPU parts through a reusable pinned host buffer with a CUDA event
        guarding buffer reuse, issuing one non-blocking H2D copy on current_stream.

        Returns True if staged asynchronously, False to fall back to direct copy_.
        """
        staging_pool = getattr(self, "_pinned_staging", None)
        lock = getattr(self, "_lock", None)
        cap_bytes = getattr(
            self, "_pinned_staging_cap_bytes", self._MAX_PINNED_STAGING_BYTES
        )
        if staging_pool is None or lock is None or total_bytes > cap_bytes:
            return False

        pinned_buf: Optional[torch.Tensor] = None
        evicted_buf: Optional[torch.Tensor] = None
        wait_event = None
        with lock:
            inflight = getattr(self, "_pinned_staging_inflight", 0)
            # Prefer a completed buffer that already fits total_bytes.
            ready_small_idx: Optional[int] = None
            busy_fit_idx: Optional[int] = None
            for idx, (buf, ev) in enumerate(staging_pool):
                is_ready = ev is None or ev.query()
                if is_ready and buf.numel() >= total_bytes:
                    pinned_buf, _ = staging_pool.pop(idx)
                    break
                if is_ready and ready_small_idx is None:
                    ready_small_idx = idx
                elif not is_ready and buf.numel() >= total_bytes and busy_fit_idx is None:
                    busy_fit_idx = idx
            if pinned_buf is None:
                if (
                    len(staging_pool) + inflight
                    < self._max_pinned_staging_buffers()
                ):
                    pass  # Allocate a fresh pinned buffer outside the lock.
                elif ready_small_idx is not None:
                    staging_pool.pop(ready_small_idx)
                elif busy_fit_idx is not None:
                    pinned_buf, wait_event = staging_pool.pop(busy_fit_idx)
                elif staging_pool:
                    evicted_buf, wait_event = staging_pool.pop(0)
                else:
                    return False
            self._pinned_staging_inflight = inflight + 1

        dma_issued = False
        event_recorded = False
        event = None
        try:
            if wait_event is not None:
                wait_event.synchronize()
            # Keep evicted_buf alive until its DMA finishes above.
            evicted_buf = None
            if pinned_buf is None:
                gran = self._PINNED_STAGING_GRANULARITY
                alloc_bytes = min(cap_bytes, ((total_bytes + gran - 1) // gran) * gran)
                try:
                    pinned_buf = torch.empty(
                        alloc_bytes, dtype=torch.uint8, pin_memory=True
                    )
                except RuntimeError:
                    return False

            offset = 0
            for part in parts:
                nbytes = part.nbytes
                if nbytes == 0:
                    continue
                pinned_buf[offset : offset + nbytes].copy_(
                    part.contiguous().view(-1).view(torch.uint8)
                )
                offset += nbytes
            with torch.cuda.device(slot_view.device):
                event = torch.cuda.Event()
                slot_view.copy_(pinned_buf[:total_bytes], non_blocking=True)
                dma_issued = True
                event.record(torch.cuda.current_stream(slot_view.device))
                event_recorded = True
            return True
        finally:
            if dma_issued and not event_recorded:
                torch.cuda.current_stream(slot_view.device).synchronize()
            with lock:
                self._pinned_staging_inflight -= 1
                if pinned_buf is not None:
                    staging_pool.append(
                        (pinned_buf, event if event_recorded else None)
                    )

    def try_stage(
        self, parts: List[torch.Tensor]
    ) -> Optional[Tuple[torch.Tensor, int]]:
        """Copy CPU part tensors into one slot, packed in list order.

        Returns ``(slot_view, slot_id)``, or ``None`` when the pool is
        currently full. Seam for future async staging (copy streams).
        """
        total_bytes = sum(p.nbytes for p in parts)
        alloc_result = self.try_alloc(total_bytes)
        if alloc_result is None:
            return None
        slot_view, _, slot_id = alloc_result
        try:
            if total_bytes == 0:
                return slot_view, slot_id
            slot_is_cuda = (
                getattr(getattr(slot_view, "device", None), "type", None) == "cuda"
            )
            if slot_is_cuda and all(
                isinstance(p, torch.Tensor) and p.is_cuda for p in parts
            ):
                offset = 0
                for part in parts:
                    nbytes = part.nbytes
                    if nbytes == 0:
                        continue
                    slot_view[offset : offset + nbytes].copy_(
                        part.contiguous().view(-1).view(torch.uint8),
                        non_blocking=True,
                    )
                    offset += nbytes
            elif (
                slot_is_cuda
                and all(isinstance(p, torch.Tensor) and not p.is_cuda for p in parts)
                and self._stage_parts_cuda_async(slot_view, parts, total_bytes)
            ):
                pass
            else:
                offset = 0
                for part in parts:
                    nbytes = part.nbytes
                    if nbytes == 0:
                        continue
                    slot_view[offset : offset + nbytes].copy_(
                        part.contiguous().view(-1).view(torch.uint8)
                    )
                    offset += nbytes
        except Exception:
            # The caller cannot clean up a slot it has not received yet.
            self.release(slot_id)
            raise
        return slot_view, slot_id

    def release_on_gc(self, obj, slot_id: int) -> weakref.finalize:
        """Release ``slot_id`` when ``obj`` is GC'd; the returned finalizer
        can be called early to release now (at-most-once either way)."""
        return weakref.finalize(obj, self.release, slot_id)

    def alloc(
        self, nbytes: int, timeout: float = 60.0
    ) -> Optional[Tuple[torch.Tensor, int, int]]:
        """Allocate `nbytes` from the pool.

        Returns ``(tensor_view, gpu_addr, slot_id)`` on success, or ``None``
        when (a) the request is bigger than the pool itself or (b) the wait
        for a free slot exceeds ``timeout`` seconds.

        When the pool is full of in-flight slots, this call blocks the
        calling thread on a Condition until a peer ``release()`` opens
        enough contiguous space.

        NOTE: no ordering guarantee — notify_all + lock race means
        large requests can starve behind small ones, plus thundering-herd.
        """
        if nbytes > self.size_bytes:
            logger.error(
                f"EmbeddingPool: requested {nbytes // (1024 * 1024)}MB "
                f"exceeds pool capacity {self.size_bytes // (1024 * 1024)}MB. "
                f"Raise SGLANG_EMBEDDING_POOL_SIZE_MB."
            )
            return None
        aligned = (nbytes + self._ALIGN - 1) & ~(self._ALIGN - 1)
        deadline = time.monotonic() + timeout
        warned = False
        with self._cond:
            while True:
                slot = self._try_alloc_locked(nbytes, aligned)
                if slot is not None:
                    return slot
                if not warned:
                    inflight_mb = self._total_inflight // (1024 * 1024)
                    cap_mb = self.size_bytes // (1024 * 1024)
                    logger.warning(
                        f"EmbeddingPool full: "
                        f"{inflight_mb}/{cap_mb}MB in-flight across "
                        f"{len(self._inflight)} requests; queueing a "
                        f"{nbytes // (1024 * 1024)}MB request. Raise "
                        f"SGLANG_EMBEDDING_POOL_SIZE_MB if this is frequent."
                    )
                    warned = True
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    logger.error(
                        f"EmbeddingPool alloc timed out after "
                        f"{timeout}s waiting for {nbytes // (1024 * 1024)}MB."
                    )
                    return None
                self._cond.wait(timeout=remaining)

    def _try_alloc_locked(
        self, nbytes: int, aligned: int
    ) -> Optional[Tuple[torch.Tensor, int, int]]:
        for i, (off, length) in enumerate(self._segments_free):
            if length >= aligned:
                if length == aligned:
                    self._segments_free.pop(i)
                else:
                    self._segments_free[i] = (off + aligned, length - aligned)
                slot_id = self._next_slot_id
                self._next_slot_id += 1
                self._inflight[slot_id] = (off, aligned)
                self._total_inflight += aligned
                view = self.buffer[off : off + nbytes]
                return view, self.base + off, slot_id
        return None

    def release(self, slot_id: int) -> None:
        """Return a previously-allocated slot to the free list and wake any
        blocked alloc() waiters."""
        with self._cond:
            seg = self._inflight.pop(slot_id, None)
            if seg is None:
                return
            off, aligned = seg
            self._total_inflight -= aligned
            self._coalesce_free_locked(off, aligned)
            self._cond.notify_all()

    def _coalesce_free_locked(self, off: int, length: int) -> None:
        self._segments_free.append((off, length))
        self._segments_free.sort()
        merged: List[Tuple[int, int]] = []
        for s_off, s_len in self._segments_free:
            if merged and merged[-1][0] + merged[-1][1] == s_off:
                p_off, p_len = merged[-1]
                merged[-1] = (p_off, p_len + s_len)
            else:
                merged.append((s_off, s_len))
        self._segments_free = merged


def _iter_part_ranges(embedding_data, dtype):
    """Yield ``(part_idx, shape, byte_start, byte_end)`` for each non-None
    part, packed in part order — the buffer layout shared by the encoder's
    RDMA writes and EmbeddingPool.try_stage."""
    elem_size = torch.tensor([], dtype=dtype).element_size()
    offset = 0
    for i in range(embedding_data.num_parts):
        shape = embedding_data.embedding_shape_list[i]
        if shape is None:
            continue
        nbytes = shape[0] * shape[1] * elem_size
        yield i, shape, offset, offset + nbytes
        offset += nbytes


def _view_pool_buffer_by_modality(raw_buffer, embedding_data, dtype):
    """Zero-copy view of raw_buffer as {modality: [total_tokens, hidden]}.

    Parts of the same modality are contiguous in raw_buffer (the encoder
    writes them modality-outer), so each modality is one reshape of the byte
    range — no per-part split, no torch.cat copy.

    Caller must keep raw_buffer's storage alive while the returned views are
    in use. The pool path binds slot release to mm_inputs GC via finalize.
    """
    # mod -> [byte_start, byte_end, total_tokens, hidden]
    mod_info: Dict[Modality, List[int]] = {}
    for i, shape, start, end in _iter_part_ranges(embedding_data, dtype):
        mod = embedding_data.modality_list[i]
        info = mod_info.get(mod)
        if info is None:
            mod_info[mod] = [start, end, shape[0], shape[1]]
        else:
            assert info[3] == shape[1], (
                f"hidden_dim mismatch in modality {mod}: {info[3]} vs {shape[1]}"
            )
            assert info[1] == start, f"non-contiguous parts in modality {mod}"
            info[1] = end
            info[2] += shape[0]
    return {
        mod: raw_buffer[s:e].view(dtype).reshape(tokens, hidden)
        for mod, (s, e, tokens, hidden) in mod_info.items()
    }


class WaitingListSync:
    """Collectives over the scheduler ranks that share one waiting list: the
    TP group without DP attention, one DP shard (attn-TP x attn-CP) with it.
    No single group spans both shard factors, so each collective runs along
    every factor in turn; ranks of other DP shards hold other requests."""

    def __init__(self, groups: Sequence[Any] = ()):
        self._groups = [group for group in groups if group.world_size > 1]
        self.size = math.prod(group.world_size for group in self._groups)

    @classmethod
    def for_scheduler(cls, parallel) -> "WaitingListSync":
        # The ranks that receive the same work requests (SchedulerRequestReceiver).
        if parallel.attn_dp_enabled:
            return cls((parallel.attn_tp_group, parallel.attn_cp_group))
        return cls((parallel.tp_group,))

    @property
    def is_first_rank(self) -> bool:
        return all(group.rank_in_group == 0 for group in self._groups)

    _SHM_INT_DTYPES = (
        torch.int8,
        torch.uint8,
        torch.int16,
        torch.int32,
        torch.int64,
    )

    def all_reduce_min_(self, tensor: torch.Tensor) -> None:
        if not self._groups:
            return
        if (
            len(self._groups) == 1
            and shm_collectives_enabled()
            and tensor.device.type == "cpu"
            and tensor.dtype in self._SHM_INT_DTYPES
            and tensor.numel() > 0
        ):
            values = [int(v) for v in tensor.reshape(-1).tolist()]
            reduced = try_shm_all_reduce_flags(
                values, self._groups[0].cpu_group, torch.distributed.ReduceOp.MIN
            )
            if reduced is not None:
                tensor.copy_(
                    torch.tensor(
                        reduced, dtype=tensor.dtype, device=tensor.device
                    ).reshape_as(tensor)
                )
                return
        for group in self._groups:
            torch.distributed.all_reduce(
                tensor, op=torch.distributed.ReduceOp.MIN, group=group.cpu_group
            )

    def all_reduce_max_flag(self, flag: int) -> Optional[int]:
        """All-reduce a single int flag with MAX over SHM; None if SHM unavailable."""
        if not self._groups:
            return int(flag)
        if len(self._groups) != 1 or not shm_collectives_enabled():
            return None
        reduced = try_shm_all_reduce_flags(
            [int(flag)], self._groups[0].cpu_group, torch.distributed.ReduceOp.MAX
        )
        if reduced is None:
            return None
        return int(reduced[0])

    def all_gather_object(self, obj: Any) -> List[Any]:
        values = [obj]
        for group in self._groups:
            values = [
                value for part in group.all_gather_object(values) for value in part
            ]
        return values


# Decode's /preprocess_meta wait before it dispatches the encode instead; the
# meta call runs CPU preprocessing only. Arbitrary.
_META_TIMEOUT_S = 30.0
# Measured: a dropped SYN costs ~7 s of kernel retries; another encoder can answer.
_META_CONNECT_TIMEOUT_S = 1.0
_CLIENT_ERROR_STATUSES = (HTTPStatus.BAD_REQUEST, HTTPStatus.UNPROCESSABLE_ENTITY)


def _get_waiting_list_sync(receiver) -> WaitingListSync:
    sync = getattr(receiver, "waiting_list_sync", None)
    if sync is not None:
        return sync
    tp_group = getattr(receiver, "tp_group", None)
    if (
        tp_group is not None
        and getattr(tp_group, "cpu_group", None) is not None
        and getattr(tp_group, "world_size", 1) > 1
    ):
        return WaitingListSync((tp_group,))
    return WaitingListSync()


def _get_wait_timeout(receiver) -> float:
    if hasattr(receiver, "wait_timeout"):
        return receiver.wait_timeout
    return receiver.recv_timeout


class MMReceiverBase(ABC):
    # Whether this transport implements the encoder's /preprocess_meta.
    serves_preprocess_meta: bool = False
    # Whether its encode moves a part off an encoder it cannot connect to.
    reroutes_unreachable_parts: bool = False
    # Class-level default for instances built without running __init__.
    dsv41_epd: bool = False

    @property
    def wait_timeout(self) -> float:
        return self.recv_timeout

    @wait_timeout.setter
    def wait_timeout(self, value: float) -> None:
        self.recv_timeout = value

    def __init__(
        self,
        server_args: ServerArgs,
        dtype: Optional[torch.dtype] = None,
        hf_config: Optional[PretrainedConfig] = None,
        scheduler: Optional["Scheduler"] = None,
        encode_urls: Optional[List[str]] = None,
    ):
        self.context = zmq.asyncio.Context(20)
        # Scheduler-side receive is polled synchronously. Keep one regular ZMQ
        # context alive for the process instead of creating a temporary context
        # whose destruction also closes its per-request socket.
        self.scheduler_context = zmq.Context()
        self.encoder_transfer_backend = get_disagg().encoder_transfer_backend
        # When ``encode_urls`` is shared with an :class:`EncoderBootstrapServer`
        # (tokenizer manager process), it grows / shrinks in place as encoders
        # register or unregister; the receiver always sees the current set.
        # When None (e.g. in a scheduler subprocess that has no in-process
        # bootstrap), fall back to a snapshot of the static --encoder-urls.
        self.encode_urls: List[str] = (
            encode_urls if encode_urls is not None else list(get_disagg().encoder_urls)
        )
        self.recv_timeout = envs.SGLANG_ENCODER_RECV_TIMEOUT.get()
        self.unreachable_encoders = UnreachableEncoders(_unreachable_ttl_s())
        # PD attempts share URL image downloads on the encoder, and decode
        # rebuilds its inputs from encoder metadata (EpdMetaInputs).
        self.dsv41_epd = dsv41_sm90_on("epd")
        self.host = get_local_ip_auto(get_serving().host)
        # A scheduler-side receiver works across its TP group; the tokenizer
        # side has no placement.
        parallel = get_parallel()
        self.tp_rank = parallel.tp_rank if scheduler is not None else None
        self.tp_size = parallel.tp_size
        self.tp_group = parallel.tp_group if scheduler is not None else None
        self.waiting_list_sync = (
            WaitingListSync.for_scheduler(parallel)
            if scheduler is not None
            else WaitingListSync()
        )
        self.nnodes = get_parallel().nnodes
        self.hostname = get_local_ip_auto()
        self.waiting_list: List[WaitingMMRequestBase] = []
        self.waiting_by_rid: Dict[str, WaitingMMRequestBase] = {}
        self.registration_runner = None
        self._image_cleanup_runner = None
        self.scheduler_embedding_port = None
        self.scheduler_recv_socket = None
        if (
            self.encoder_transfer_backend == "zmq_to_scheduler"
            and scheduler is not None
        ):
            self.registration_runner = _ReceiveRegistrationRunner(
                f"encoder-receive-registration-{self.tp_rank}"
            )
            (
                self.scheduler_embedding_port,
                self.scheduler_recv_socket,
            ) = get_zmq_socket_on_host(
                self.scheduler_context,
                zmq.PULL,
                host=self.hostname,
                tcp_keepalive=True,
            )
            logger.info(
                "Scheduler TP rank %s reuses ZMQ embedding port %s",
                self.tp_rank,
                self.scheduler_embedding_port,
            )
        self.scheduler = scheduler
        self.device_type = torch.device(get_device().device).type
        self.gpu_id = get_device().gpu_id if scheduler is not None else 0
        self.prewarm_registry = EpdPrefixPrewarmRegistry()
        self.embedding_pool = None

        self.model_type = (
            getattr(hf_config, "model_type", "").lower()
            if hf_config is not None
            else None
        )
        if self.encoder_transfer_backend == "mooncake":
            self.dtype = dtype
            self.embeddings_engine = get_mooncake_transfer_engine()
            if self.embeddings_engine is None:
                from sglang.srt.distributed.device_communicators.mooncake_transfer_engine import (
                    init_mooncake_transfer_engine,
                )

                self.embeddings_engine = init_mooncake_transfer_engine(
                    hostname=self.host,
                    ib_device=(
                        get_disagg().disaggregation_ib_device
                        or get_exec().moe.mooncake_ib_device
                    ),
                )
            pool_mb = envs.SGLANG_EMBEDDING_POOL_SIZE_MB.get()
            if pool_mb and pool_mb > 0 and scheduler is not None:
                try:
                    self.embedding_pool = EmbeddingPool(
                        device_type=self.device_type,
                        gpu_id=self.gpu_id,
                        size_bytes=pool_mb * 1024 * 1024,
                        engine=self.embeddings_engine,
                    )
                except Exception:
                    logger.exception(
                        "Failed to allocate EmbeddingPool, "
                        "falling back to per-request register"
                    )
                    self.embedding_pool = None
            if hf_config is not None:
                self._init_mm_processor(server_args, hf_config)
        elif self.encoder_transfer_backend == "zmq_to_scheduler":
            # Unlike mooncake, do NOT apply the default pool size: explicitly
            # set SGLANG_EMBEDDING_POOL_SIZE_MB=<MB> to bound received
            # embeddings on GPU; unset/0 keeps the unpooled CPU receive.
            if envs.SGLANG_EMBEDDING_POOL_SIZE_MB.is_set() and scheduler is not None:
                pool_mb = envs.SGLANG_EMBEDDING_POOL_SIZE_MB.get()
                if pool_mb and pool_mb > 0:
                    try:
                        self.embedding_pool = EmbeddingPool(
                            device_type=self.device_type,
                            gpu_id=self.gpu_id,
                            size_bytes=pool_mb * 1024 * 1024,
                        )
                    except Exception:
                        logger.exception(
                            "Failed to allocate EmbeddingPool, "
                            "falling back to unpooled receive"
                        )
                        self.embedding_pool = None
            if hf_config is not None:
                self._init_mm_processor(
                    server_args,
                    hf_config,
                    model_config=(
                        getattr(self.scheduler, "model_config", None)
                        if self.scheduler is not None
                        else None
                    ),
                )

    def _init_mm_processor(
        self,
        server_args: "ServerArgs",
        hf_config: "PretrainedConfig",
        model_config=None,
    ):
        """Load processor and initialize mm_processor, shared by all backends."""
        transport_mode = determine_tensor_transport_mode()
        import_processors("sglang.srt.multimodal.processors")
        register_token_space_models()

        extra_kwargs = {}
        if get_serving().tokenizer_backend is not None:
            extra_kwargs["tokenizer_backend"] = get_serving().tokenizer_backend

        _processor = get_processor(
            get_serving().tokenizer_path,
            tokenizer_mode=get_serving().tokenizer_mode,
            trust_remote_code=get_model().trust_remote_code,
            revision=get_model().revision,
            image_processor_backend=get_mm().image_processor_backend,
            **extra_kwargs,
        )

        enable_adaptive_dispatch_to_encoder = (
            get_disagg().enable_adaptive_dispatch_to_encoder
        )
        mm_processor_kwargs = {}
        if model_config is not None:
            mm_processor_kwargs["model_config"] = model_config
        self.mm_processor = get_mm_processor(
            hf_config,
            server_args,
            _processor,
            transport_mode,
            skip_mm_pool=not enable_adaptive_dispatch_to_encoder,
            **mm_processor_kwargs,
        )

    @abstractmethod
    def process_waiting_requests(self, recv_reqs):
        pass

    def release_aborted_images(self, states, rid="", abort_all=False):
        """Tokenizer aborts can precede creation of a scheduler waiting request."""
        for state in states:
            obj = state.obj
            if (
                isinstance(obj, GenerateReqInput)
                and obj.encoder_urls
                and (abort_all or obj.rid.startswith(rid))
            ):
                self._release_image_scope(obj, tuple(obj.encoder_urls))

    def release_completed_images(self, request_obj):
        """D completion retires a whole attempt even if P/D chose different E's.

        A P completion is too early: D may not have consumed its metadata yet.
        The frozen metadata targets also cover an encoder unregistered mid-turn.
        """
        if (
            get_disagg().disaggregation_mode != "decode"
            or not isinstance(request_obj, GenerateReqInput)
            or not request_obj.encoder_urls
        ):
            return
        urls = tuple(dict.fromkeys([*request_obj.encoder_urls, *self.encode_urls]))
        self._release_image_scope(request_obj, urls)

    def _release_aborted_image_cache(self, waiting_req):
        if not _get_waiting_list_sync(self).is_first_rank:
            return
        encoder_urls = getattr(waiting_req, "encoder_urls", None)
        if not encoder_urls:
            return
        self._release_image_scope(
            waiting_req.recv_req, tuple(encoder_urls), owner=waiting_req
        )

    def _release_image_scope(self, request_obj, urls, *, owner=None):
        """Notify E off the scheduler/tokenizer thread; TTL is the failure fallback."""
        owner = request_obj if owner is None else owner
        if (
            not self.dsv41_epd
            or not self.serves_preprocess_meta
            or getattr(owner, "_images_released", False)
        ):
            return
        scope = _request_image_scope(request_obj)
        if scope is None:
            return
        owner._images_released = True

        async def release():
            timeout = aiohttp.ClientTimeout(total=5, sock_connect=2)
            async with _encoder_client_sessions.session(timeout) as session:

                async def one(url):
                    try:
                        async with session.post(
                            f"{url.rstrip('/')}/release_request_images",
                            json={"scope": scope},
                            timeout=timeout,
                        ) as response:
                            if response.status != 200:
                                logger.warning(
                                    "Encoder image cleanup returned %s", response.status
                                )
                    except Exception:
                        logger.warning(
                            "Encoder image cleanup failed; TTL will reclaim it",
                            exc_info=True,
                        )

                await asyncio.gather(*(one(url) for url in urls))

        runner = self.registration_runner
        if runner is None:
            if self._image_cleanup_runner is None:
                self._image_cleanup_runner = _ReceiveRegistrationRunner(
                    "encoder-image-cleanup"
                )
            runner = self._image_cleanup_runner
        runner.submit(release())

    def abort_waiting_requests(self, recv_req) -> None:
        """Mark matching waiting requests FAIL and free their resources; the
        next process_waiting_requests tick reports the abort through the
        existing FAIL channel. AbortReq is broadcast, so every TP rank does
        this and the status all-reduce stays consistent."""
        reason = recv_req.finished_reason or {}
        for waiting_req in self.waiting_list:
            if not recv_req.matches(waiting_req.rid):
                continue
            if waiting_req.status in (
                WaitingMMRequestStatus.PENDING,
                WaitingMMRequestStatus.SUCCESS,
            ):
                self._release_aborted_image_cache(waiting_req)
                waiting_req._fail_and_release(
                    reason.get("message") or "Aborted by user",
                    error_code=reason.get("status_code") or 400,
                )
                waiting_req.release_resources()
                logger.info(f"Abort waiting mm request. rid={waiting_req.rid}")

    async def recv_mm_data(
        self, request_obj, mm_processor, prompt, need_wait_for_mm_inputs=True
    ):
        req_id = None
        recv_socket = None
        encode_task = None
        recv_task = None
        send_time = time.monotonic()
        try:
            # ``self.encode_urls`` is shared by reference with the bootstrap
            # server (when running) so it always reflects the current set.
            # Snapshot once for the duration of this request to avoid races
            # against concurrent register / unregister.
            encode_urls = self._reachable_encode_urls()

            if len(encode_urls) == 0 or not need_wait_for_mm_inputs:
                return None
            req_id = uuid.uuid4().hex
            embedding_port, recv_socket = get_zmq_socket_on_host(
                self.context, zmq.PULL, host=self.host
            )
            mm_data = self._extract_url_data(request_obj)
            modalities = [m.get("modality") for m in mm_data]
            logger.info(
                f"[{req_id}] Sending encode request to E, "
                f"modalities={modalities}, num_items={len(mm_data)}"
            )
            send_time = time.monotonic()
            encode_task = asyncio.create_task(
                self.encode(
                    req_id,
                    mm_data,
                    embedding_port,
                    "encode",
                    encode_urls=encode_urls,
                )
            )
            # Parts stream onto the socket while other parts are still
            # encoding, so receive concurrently with the dispatch; the dispatch
            # result only matters for failing fast when nothing will arrive.
            recv_task = asyncio.create_task(
                self._recv_mm_data(req_id, recv_socket, mm_processor, prompt)
            )
            done, _ = await asyncio.wait(
                {encode_task, recv_task},
                timeout=self.recv_timeout,
                return_when=asyncio.FIRST_COMPLETED,
            )
            if (
                done
                and recv_task not in done
                and (
                    encode_task.exception() is not None
                    or encode_task.result() is not None
                )
            ):
                logger.warning(
                    f"[{req_id}] Encoder dispatch failed; skipping embedding wait"
                )
                return None
            result = await asyncio.wait_for(
                recv_task,
                timeout=self.recv_timeout - (time.monotonic() - send_time),
            )
            elapsed = time.monotonic() - send_time
            logger.info(f"[{req_id}] Received embedding from E in {elapsed:.3f}s")
            return result
        except asyncio.TimeoutError:
            elapsed = time.monotonic() - send_time
            logger.warning(f"[{req_id}] Embedding recv timeout after {elapsed:.3f}s")
            return None
        finally:
            tasks = [task for task in (encode_task, recv_task) if task is not None]
            for task in tasks:
                if not task.done():
                    task.cancel()
            if tasks:
                await asyncio.gather(*tasks, return_exceptions=True)
            if recv_socket is not None:
                recv_socket.close(linger=0)

    async def _recv_mm_data(self, req_id, recv_socket, mm_processor, prompt):
        """zmq_to_tokenizer receive: embedding parts arrive as 2-frame ZMQ
        messages on the tokenizer's PULL socket. (mooncake/zmq_to_scheduler lands on scheduler ranks via
        WaitingMMRequest.)"""
        if req_id is None:
            return None

        recv_embedding_data: MultiModalEmbeddingData = None

        try:
            while recv_embedding_data is None or not recv_embedding_data.ready:
                parts = await recv_socket.recv_multipart(copy=False)
                if not parts:
                    continue
                recv_obj: EmbeddingData = safe_pickle_loads(parts[0])
                if not _embedding_part_matches_request(recv_obj, req_id):
                    continue
                if getattr(recv_obj, "error_msg", None) is not None:
                    logger.warning(
                        f"Encoder error for req_id={req_id}: {recv_obj.error_msg} "
                        f"error_code={getattr(recv_obj, 'error_code', None)}"
                    )
                    return None
                logger.debug("recv_obj=%s", recv_obj)
                if len(parts) < 2:
                    logger.error(
                        "zmq_to_tokenizer expected 2-part message, got %d parts",
                        len(parts),
                    )
                    return None
                buffer = parts[1].buffer if hasattr(parts[1], "buffer") else parts[1]
                # Clone so we don't depend on ZMQ buffer after next recv.
                recv_obj.embedding = (
                    torch.frombuffer(buffer, dtype=recv_obj.dtype)
                    .reshape(recv_obj.shape)
                    .clone()
                )
                recv_embedding_data = _aggregate_embedding_part(
                    recv_embedding_data, recv_obj, self.model_type
                )

            recv_embedding = recv_embedding_data.get_embedding(is_concat=True)
            return mm_processor.get_validated_mm_data(
                prompt,
                recv_embedding,
                **recv_embedding_data.get_mm_extra_meta(),
            )
        except Exception:
            logger.exception(
                "Failed to receive encoder embeddings for req_id=%s", req_id
            )
            return None
        finally:
            recv_socket.close()

    def send_encode_request(
        self, obj, time_stats_json=None, on_dispatch_error=None
    ) -> Optional[EncodeDispatch]:
        return self._send_encode_request(
            obj,
            time_stats_json=time_stats_json,
            on_dispatch_error=on_dispatch_error,
        )

    def _send_encode_request(
        self, obj, time_stats_json=None, on_dispatch_error=None
    ) -> Optional[EncodeDispatch]:
        mm_data = self._extract_url_data(obj)
        if obj.rid is None:
            obj.rid = uuid.uuid4().hex

        # ``self.encode_urls`` is the shared list maintained by the bootstrap
        # server (and pre-populated with --encoder-urls); take a snapshot for
        # the duration of this dispatch.
        encode_urls = self._reachable_encode_urls()

        if mm_data and encode_urls:
            logger.info(
                f"Dispatching {len(mm_data)} mm items to {len(encode_urls)} "
                f"encoder(s) {encode_urls} for request {obj.rid}"
            )
            obj.need_wait_for_mm_inputs = True

            num_items_assigned, encoder_spans = self._plan_encoder_dispatch(
                mm_data, encode_urls
            )
            if encoder_spans is None:
                encoder_spans = spans_from_assignment(num_items_assigned)
            obj.num_items_assigned = num_items_assigned
            obj.mm_encoder_spans = encoder_spans
            # Freeze the encoder URL snapshot onto obj so the scheduler
            # subprocess uses the same list when indexing encoder_idx.
            obj.encoder_urls = encode_urls
            # P and D may both encode one client request (decode's metadata
            # fallback), and an aborted rid can come back before the encoder
            # retires its old embedding and registered memory.
            obj.encoder_req_id = uuid.uuid4().hex
            dispatch = EncodeDispatch(
                num_items_assigned,
                encoder_spans,
                encode_urls,
                self.unreachable_encoders,
                reroutable=self.dsv41_epd and self.reroutes_unreachable_parts,
            )

            encode_thread = threading.Thread(
                target=self._run_encode_in_thread,
                args=(
                    obj.encoder_req_id,
                    mm_data,
                    "encode",
                    num_items_assigned,
                    encode_urls,
                    time_stats_json,
                    dispatch.scheduler_ready,
                    on_dispatch_error,
                    encoder_spans,
                    dispatch,
                    obj.rid,
                ),
                daemon=True,
            )
            encode_thread.start()
            return dispatch
        else:
            # No encoder URLs available (bootstrap may not have any registered yet);
            # reset the flag so the scheduler does not wait for embeddings that will
            # never arrive.  A warning is emitted so the user can diagnose why
            # disaggregation is not happening for this request.
            if mm_data:
                logger.warning(
                    f"No encoder URLs available for request {obj.rid}; "
                    "processing without encoder disaggregation."
                )
            obj.need_wait_for_mm_inputs = False
            return None

    def _reachable_encode_urls(self) -> List[str]:
        """Snapshot of the encoder list without those this process just failed
        to connect to; if that is all of them the record is stale, so keep them."""
        encode_urls = list(self.encode_urls)
        return [
            url for url in encode_urls if not self.unreachable_encoders.contains(url)
        ] or encode_urls

    def _plan_encoder_dispatch(self, mm_data, encode_urls):
        """(per-encoder totals, encoder spans): rendezvous spans when several
        HTTP encoders are registered, else None and contiguous chunks."""
        if (
            self.dsv41_epd
            and envs.SGLANG_ENCODER_DISPATCH_AFFINITY.get()
            and len(encode_urls) > 1
            and envs.SGLANG_ENCODER_MM_RECEIVER_MODE.get() != "grpc"
        ):
            return EncoderAffinityRouter.for_urls(tuple(encode_urls)).build_spans(
                mm_data, spread=dsv41_sm90_role() in ("prefill", "decode")
            )
        return self._assign_items_by_modality(mm_data, len(encode_urls)), None

    async def fetch_mm_meta_inputs(self, *, request_obj, mm_processor, prompt):
        """Decode-side EPD: rebuild mm_inputs from encoder preprocess metadata
        without ever receiving the embedding. None means try a remote encode."""
        mm_data = self._extract_url_data(request_obj)
        encode_urls = self._reachable_encode_urls()
        if not mm_data or not encode_urls:
            return None
        # Keep request-local targets for normal completion and early abort,
        # including a peer no longer present in the live registry at finish.
        request_obj.encoder_urls = encode_urls
        req_id = uuid.uuid4().hex
        parts = dispatch_parts(*self._plan_encoder_dispatch(mm_data, encode_urls))
        start_time = time.monotonic()
        try:
            metas = await asyncio.wait_for(
                self.preprocess_meta(req_id, mm_data, parts, encode_urls),
                timeout=_META_TIMEOUT_S,
            )
        except asyncio.TimeoutError:
            logger.warning(
                f"[{req_id}] Encoder preprocess meta timed out after {_META_TIMEOUT_S}s"
            )
            return None
        except HTTPException:
            # Definitively invalid media cannot be repaired by another encode.
            raise
        except Exception as e:
            logger.warning(f"[{req_id}] Encoder preprocess meta failed: {e}")
            return None
        if metas is None:
            return None
        try:
            output = build_mm_inputs_from_meta(
                metas, req_id, mm_processor, prompt, self.model_type
            )
        except Exception as e:
            # Processors whose get_mm_data needs an embedding fall back too.
            logger.warning(f"[{req_id}] Rebuilding mm_inputs from meta failed: {e}")
            return None
        logger.info(
            f"[{req_id}] Rebuilt mm_inputs from encoder preprocess meta in "
            f"{time.monotonic() - start_time:.3f}s"
        )
        return output

    async def preprocess_meta(self, req_id, mm_data, parts, encode_urls):
        raise NotImplementedError

    def _sync_fail_info_across_tp(self, waiting_req: WaitingMMRequestBase) -> None:
        """Share encoder error fields across TP ranks before abort.

        The encoder sends ZMQ error signals to each TP rank's receive socket,
        but they can arrive at different times. ``all_reduce`` on status makes
        every rank enter FAIL together while only some ranks have populated
        ``error_msg`` / ``error_code``. attn_tp_rank 0 streams the abort to the
        client, so merge the best-known payload from all ranks first.
        """
        waiting_list_sync = _get_waiting_list_sync(self)
        if waiting_list_sync.size <= 1:
            return

        gathered = waiting_list_sync.all_gather_object(
            (waiting_req.error_msg, waiting_req.error_code)
        )
        best_msg = waiting_req.error_msg
        best_code = waiting_req.error_code
        for msg, code in gathered:
            if msg is not None:
                best_msg = msg
            if code is not None:
                best_code = code
        waiting_req.error_msg = best_msg
        waiting_req.error_code = best_code

    # For zmq_to_scheduler
    def _drain_scheduler_embeddings(self):
        if self.scheduler_recv_socket is None:
            return

        while True:
            try:
                parts = self.scheduler_recv_socket.recv_multipart(
                    flags=zmq.NOBLOCK, copy=False
                )
            except zmq.Again:
                return

            try:
                recv_obj: EmbeddingData = safe_pickle_loads(parts[0])
            except Exception as error:
                logger.warning(
                    "Dropping malformed embedding data from the shared "
                    "scheduler socket: %s",
                    error,
                )
                continue
            rid = _resolve_embedding_part_request_id(recv_obj)
            if rid is None:
                continue
            waiting_req = self.waiting_by_rid.get(rid)
            if waiting_req is None:
                logger.warning(
                    "Dropping embedding data for inactive request %s", recv_obj.req_id
                )
                continue
            waiting_req.consume_parts(parts)

    def _process_waiting_requests(self, recv_reqs, waiting_cls, **extra_kwargs):
        new_recv_reqs = []
        abort_reqs = []
        for recv_req in recv_reqs:
            if isinstance(recv_req, EncoderDispatchErrorReq):
                waiting_req = self.waiting_by_rid.get(_encoder_request_id(recv_req))
                if waiting_req is None:
                    logger.debug(
                        "Ignoring encoder dispatch error for inactive request %s",
                        recv_req.rid,
                    )
                else:
                    waiting_req._fail_and_release(
                        recv_req.error_msg, recv_req.error_code
                    )
                continue

            if isinstance(recv_req, AbortReq):
                self.abort_waiting_requests(recv_req)
                new_recv_reqs.append(recv_req)
                continue

            if (
                isinstance(recv_req, TokenizedGenerateReqInput)
                and recv_req.need_wait_for_mm_inputs is True
            ):
                # Use the URL snapshot frozen by the tokenizer when it
                # computed num_items_assigned -- the encoder_idx values in
                # that assignment must index into this exact list.  Falling
                # back to ``self.encode_urls`` would only matter if the
                # tokenizer never set encoder_urls (legacy / static path).
                encode_urls = recv_req.encoder_urls or list(self.encode_urls)

                waiting_list_sync = _get_waiting_list_sync(self)
                waiting_req = None
                local_error = None
                try:
                    waiting_req = waiting_cls(
                        rid=recv_req.rid,
                        recv_req=recv_req,
                        mm_processor=self.mm_processor,
                        encoder_urls=encode_urls,
                        model_type=self.model_type,
                        host_name=self.hostname,
                        # Only this waiting list's ranks pull or register.
                        receive_count=waiting_list_sync.size,
                        zmq_context=(
                            None
                            if self.scheduler_recv_socket is not None
                            else self.scheduler_context
                        ),
                        embedding_port=self.scheduler_embedding_port,
                        requires_mm_token_modalities=bool(
                            getattr(
                                getattr(self.scheduler, "model_config", None),
                                "requires_mm_token_modalities",
                                False,
                            )
                        ),
                        **extra_kwargs,
                    )
                    self.waiting_by_rid[_encoder_request_id(waiting_req.recv_req)] = (
                        waiting_req
                    )
                    waiting_req.send_encode_request()
                except Exception as error:
                    local_error = f"{type(error).__name__}: {error}"
                    logger.exception(
                        "Failed to start multimodal receive for rid=%s", recv_req.rid
                    )

                # The status all-reduce below requires every rank of this
                # waiting list to append exactly the same requests. Agree on
                # startup before appending. Fast-path the error-free case with
                # a single-int SHM MAX all-reduce to avoid Gloo all_gather_object
                # on every multimodal request arrival.
                if waiting_list_sync.size <= 1:
                    rank_errors = [local_error]
                else:
                    any_error = waiting_list_sync.all_reduce_max_flag(
                        1 if local_error is not None else 0
                    )
                    if any_error == 0:
                        rank_errors = [None] * waiting_list_sync.size
                    else:
                        rank_errors = waiting_list_sync.all_gather_object(local_error)
                failed_ranks = [
                    rank for rank, error in enumerate(rank_errors) if error is not None
                ]
                if failed_ranks:
                    details = "; ".join(
                        f"rank {rank}: {rank_errors[rank]}" for rank in failed_ranks
                    )
                    error_msg = f"Failed to start multimodal receive ({details})"
                    logger.error(error_msg)
                    if waiting_req is not None:
                        try:
                            waiting_req.release_resources()
                        except Exception:
                            logger.exception(
                                "Failed to release multimodal receive resources "
                                "for rid=%s",
                                waiting_req.rid,
                            )
                        try:
                            waiting_req.close_recv_socket()
                        except Exception:
                            logger.exception(
                                "Failed to close multimodal receive socket for rid=%s",
                                waiting_req.rid,
                            )
                        self.waiting_by_rid.pop(
                            _encoder_request_id(waiting_req.recv_req), None
                        )
                    abort_reqs.append(
                        (
                            self.create_req(recv_req),
                            error_msg,
                            HTTPStatus.INTERNAL_SERVER_ERROR,
                        )
                    )
                    continue

                self.waiting_list.append(waiting_req)
            else:
                new_recv_reqs.append(recv_req)

        if len(self.waiting_list) == 0:
            return new_recv_reqs, abort_reqs

        self._drain_scheduler_embeddings()
        current_time = time.time()
        wait_timeout = _get_wait_timeout(self)
        prewarm_registry = getattr(self, "prewarm_registry", None)
        waiting_list_sync = _get_waiting_list_sync(self)
        local_status = []
        for waiting_req in self.waiting_list:
            # Per-request sockets receive here; shared-socket requests use this
            # tick to retry pool staging after _drain_scheduler_embeddings().
            waiting_req._try_recv_mm_data()
            if (
                waiting_req.status == WaitingMMRequestStatus.PENDING
                and current_time - waiting_req.start_time > wait_timeout
            ):
                waiting_req.status = WaitingMMRequestStatus.TIMEOUT
                waiting_req.release_resources()
                waiting_req.close_recv_socket()
            status = waiting_req.status
            if (
                status == WaitingMMRequestStatus.SUCCESS
                and prewarm_registry is not None
                and prewarm_registry.should_hold(waiting_req.recv_req)
            ):
                # Ready, but its prefix prewarm has not inserted its KV yet; the
                # min-reduction below keeps every rank waiting if any rank holds.
                status = WaitingMMRequestStatus.PENDING
            local_status.append(status)

        local_status = torch.tensor(local_status, device="cpu", dtype=torch.int32)

        waiting_list_sync.all_reduce_min_(local_status)

        new_waiting = []
        for i, waiting_req in enumerate(self.waiting_list):
            status_value = local_status[i].item()
            if status_value == WaitingMMRequestStatus.SUCCESS:
                new_recv_reqs.append(waiting_req.recv_req)
            elif status_value == WaitingMMRequestStatus.FAIL:
                self._release_aborted_image_cache(waiting_req)
                self._sync_fail_info_across_tp(waiting_req)
                logger.error(
                    f"Waiting request {waiting_req.rid} failed: {waiting_req.error_msg} {waiting_req.error_code = }"
                )
                # A peer's FAIL can force-abort this locally PENDING/SUCCESS
                # rank, so release any buffer/slot it still holds.
                waiting_req.release_resources()
                abort_reqs.append(
                    (
                        self.create_req(waiting_req.recv_req),
                        waiting_req.error_msg,
                        waiting_req.error_code,
                    )
                )
            elif status_value == WaitingMMRequestStatus.TIMEOUT:
                self._release_aborted_image_cache(waiting_req)
                logger.error(
                    f"Timed out waiting for image embeddings for request {waiting_req.rid}"
                )
                waiting_req.release_resources()
                abort_reqs.append(
                    (
                        self.create_req(waiting_req.recv_req),
                        f"Timeout waiting for image embedding after {wait_timeout}s",
                        # The client did not time out; its upstream (the encoder) did.
                        HTTPStatus.GATEWAY_TIMEOUT,
                    )
                )
            else:  # status_value == WaitingMMRequestStatus.PENDING
                new_waiting.append(waiting_req)
                continue
            waiting_req.close_recv_socket()
            self.waiting_by_rid.pop(_encoder_request_id(waiting_req.recv_req), None)

        self.waiting_list = new_waiting
        return new_recv_reqs, abort_reqs

    def _run_encode_in_thread(
        self,
        req_id,
        mm_data,
        endpoint_encode,
        num_items_assigned,
        encode_urls=None,
        time_stats_json=None,
        scheduler_dispatch_ready=None,
        on_dispatch_error=None,
        encoder_spans=None,
        dispatch: Optional[EncodeDispatch] = None,
        logical_req_id: Optional[str] = None,
    ):
        # ``embedding_port`` is always None on this path: zmq_to_scheduler /
        # mooncake ranks register their receive ports with the encoder later
        # via /scheduler_receive_url, so the dispatch itself carries no port.
        try:
            dispatch_error = asyncio.run(
                self.encode(
                    req_id=req_id,
                    mm_data=mm_data,
                    embedding_port=None,
                    endpoint_encode=endpoint_encode,
                    num_items_assigned=num_items_assigned,
                    encode_urls=encode_urls,
                    time_stats_json=time_stats_json,
                    encoder_spans=encoder_spans,
                    dispatch=dispatch,
                )
            )
        except Exception as e:
            logger.error(f"Encode failed for request {req_id}: {e}", exc_info=True)
            dispatch_error = EncoderDispatchErrorReq(
                rid=req_id,
                error_msg=str(e),
                error_code=int(
                    _encoder_failure_status(e, HTTPStatus.INTERNAL_SERVER_ERROR)
                ),
            )
        finally:
            if dispatch is not None:
                dispatch.mark_routing_settled()

        if dispatch_error is not None and on_dispatch_error is not None:
            if logical_req_id is not None:
                dispatch_error.rid = logical_req_id
                dispatch_error.encoder_req_id = req_id
            scheduler_dispatch_ready.wait()
            on_dispatch_error(dispatch_error)

    def create_req(self, recv_req: TokenizedGenerateReqInput):
        from sglang.srt.managers.req import Req

        req = Req(
            recv_req.rid,
            recv_req.input_text,
            recv_req.input_ids if recv_req.input_ids is not None else array("q"),
            recv_req.sampling_params,
            return_logprob=recv_req.return_logprob,
            top_logprobs_num=recv_req.top_logprobs_num,
            token_ids_logprob=recv_req.token_ids_logprob,
            stream=recv_req.stream,
            lora_id=recv_req.lora_id,
            input_embeds=recv_req.input_embeds,
            custom_logit_processor=recv_req.custom_logit_processor,
            require_reasoning=recv_req.require_reasoning,
            return_hidden_states=recv_req.return_hidden_states,
            return_routed_experts=recv_req.return_routed_experts,
            routed_experts_start_len=recv_req.routed_experts_start_len,
            eos_token_ids=self.scheduler.model_config.hf_eos_token_id,
            bootstrap_host=recv_req.bootstrap_host,
            bootstrap_port=recv_req.bootstrap_port,
            bootstrap_room=recv_req.bootstrap_room,
            disagg_mode=self.scheduler.disaggregation_mode,
            routed_dp_rank=recv_req.routed_dp_rank,
            disagg_prefill_dp_rank=recv_req.disagg_prefill_dp_rank,
            vocab_size=self.scheduler.model_config.token_id_vocab_size,
            priority=recv_req.priority,
            metrics_collector=(
                self.scheduler.metrics_collector
                if self.scheduler.metrics_reporter.enable_metrics
                else None
            ),
            extra_key=recv_req.extra_key,
            cache_salt=recv_req.cache_salt,
            http_worker_ipc=recv_req.http_worker_ipc,
            dllm_config=self.scheduler.dllm_config,
        )
        req.tokenizer = self.scheduler.tokenizer
        return req

    def _assign_items_by_modality(
        self, mm_data, encoder_num, random_shuffle=True
    ) -> Dict:
        """
        Assign multimodal items across encoders by modality with cross-modality load balancing.

        Args:
            mm_data: List of multimodal data items, each with a "modality" key
            encoder_num: Number of encoders
            random_shuffle: Whether to shuffle the encoder indices

        Returns:
            Dictionary mapping modality to list of assignment counts per encoder
            Format: {modality: [count_for_encoder_0, count_for_encoder_1, ...]}
        """
        encode_idx = list(range(encoder_num))
        if random_shuffle:
            random.shuffle(encode_idx)
        # Get unique modalities with order preserved
        modalities = list(dict.fromkeys(mm_item.get("modality") for mm_item in mm_data))
        # Use OrderedDict to explicitly maintain modality order
        num_items_assigned = OrderedDict()
        current_offset = 0

        for modality in modalities:
            mm_data_modality = [
                mm_item for mm_item in mm_data if mm_item.get("modality") == modality
            ]
            num_items = len(mm_data_modality)
            if num_items == 0:
                continue

            base = num_items // len(encode_idx)
            remainder = num_items % len(encode_idx)
            # Rotate assignments based on current_offset to balance load across modalities
            assignments = [0] * len(encode_idx)
            for i in range(len(encode_idx)):
                # keep shuffle order when assigning items to encoders
                pos_in_shuffled = (current_offset + i) % len(encode_idx)
                actual_encoder_idx = encode_idx[pos_in_shuffled]
                assignments[actual_encoder_idx] = base + (1 if i < remainder else 0)
            num_items_assigned[modality] = assignments
            current_offset = (current_offset + remainder) % len(encode_idx)

        return num_items_assigned

    def _extract_url_data(self, request_obj: GenerateReqInput) -> List[Dict]:
        def flatten_mm_items(items):
            if not isinstance(items, list):
                return [items]

            flat = []
            for item in items:
                if isinstance(item, (list, tuple)):
                    flat.extend(flatten_mm_items(list(item)))
                else:
                    flat.append(item)
            return flat

        def to_raw_url(mm_item):
            if isinstance(mm_item, (ImageData, VideoData)):
                return mm_item.url
            if isinstance(mm_item, dict):
                # tolerate {"url": ...} shaped payloads
                return mm_item.get("url", mm_item)
            return mm_item

        mm_data = []
        image_hashes = request_obj.mm_content_hashes
        image_index = 0
        request_scope = (
            _request_image_scope(request_obj) if self.dsv41_epd else None
        )
        for mm_items, modality in [
            (request_obj.image_data, Modality.IMAGE),
            (request_obj.video_data, Modality.VIDEO),
            (request_obj.audio_data, Modality.AUDIO),
        ]:
            if mm_items:
                mm_items = flatten_mm_items(mm_items)
                for mm_item in mm_items:
                    if mm_item is None:
                        continue
                    raw_url = to_raw_url(mm_item)
                    if raw_url is None:
                        continue
                    entry = {
                        "url": raw_url,
                        "modality": modality,
                    }
                    entry.update(
                        media_preprocess_kwargs(mm_item, defaults={"detail": "auto"})
                    )
                    if modality == Modality.IMAGE:
                        inline_hash = (
                            mm_item.content_hash
                            if isinstance(mm_item, ImageData)
                            else (
                                mm_item.get("content_hash")
                                if isinstance(mm_item, dict)
                                else None
                            )
                        )
                        explicit_hash = (
                            image_hashes[image_index]
                            if image_hashes is not None
                            and image_index < len(image_hashes)
                            else None
                        )
                        entry["content_hash"] = explicit_hash or inline_hash
                        if (
                            request_scope is not None
                            and isinstance(raw_url, str)
                            and raw_url.startswith(("http://", "https://"))
                        ):
                            entry["_request_image_scope"] = request_scope
                        image_index += 1
                    mm_data.append(entry)
        if image_hashes is not None and image_index != len(image_hashes):
            raise ValueError(
                f"mm_content_hashes has {len(image_hashes)} entries for "
                f"{image_index} images"
            )
        return mm_data


class MMReceiverHTTP(MMReceiverBase):
    serves_preprocess_meta = True
    reroutes_unreachable_parts = True

    def __init__(
        self,
        server_args: ServerArgs,
        dtype: Optional[torch.dtype] = None,
        hf_config: Optional[PretrainedConfig] = None,
        scheduler: Optional["Scheduler"] = None,
        encode_urls: Optional[List[str]] = None,
    ):
        super().__init__(
            server_args,
            dtype=dtype,
            hf_config=hf_config,
            scheduler=scheduler,
            encode_urls=encode_urls,
        )
    # For zmq_to_scheduler and mooncake
    def process_waiting_requests(self, recv_reqs):
        if self.encoder_transfer_backend == "mooncake":
            return self._process_waiting_requests(
                recv_reqs,
                WaitingRDMARequest,
                embeddings_engine=self.embeddings_engine,
                dtype=self.dtype,
                device_type=self.device_type,
                gpu_id=self.gpu_id,
                embedding_pool=self.embedding_pool,
            )
        return self._process_waiting_requests(
            recv_reqs,
            WaitingZmqRequest,
            embedding_pool=self.embedding_pool,
            registration_runner=self.registration_runner,
        )

    async def encode(
        self,
        req_id,
        mm_data,
        embedding_port,
        endpoint_encode,
        num_items_assigned=None,
        encode_urls=None,
        time_stats_json=None,
        encoder_spans=None,
        dispatch: Optional[EncodeDispatch] = None,
    ):
        if len(mm_data) == 0:
            return

        effective_urls = encode_urls if encode_urls is not None else self.encode_urls

        if num_items_assigned is None:
            num_items_assigned = self._assign_items_by_modality(
                mm_data, len(effective_urls)
            )

        mm_data_by_modality = {}
        for mm_item in mm_data:
            mm_data_by_modality.setdefault(mm_item.get("modality"), []).append(mm_item)

        parts = dispatch_parts(num_items_assigned, encoder_spans)
        encode_requests = [
            {
                "encoder_idx": encoder_idx,
                "encoder_url": effective_urls[encoder_idx],
                "mm_items": [
                    _encoder_media_item(mm_item)
                    for mm_item in mm_data_by_modality[modality][item_start:item_end]
                ],
                "num_parts": len(parts),
                "part_idx": part_idx,
                # Per-part id to avoid key collision.
                "req_id": create_part_req_id(req_id, part_idx),
                "modality": modality.name,  # convert enum to string for json serialization
                "prefill_host": self.host,
                "embedding_port": embedding_port,
                "time_stats_json": time_stats_json,
            }
            for modality, part_idx, encoder_idx, item_start, item_end in parts
        ]

        trace_config = aiohttp.TraceConfig()
        trace_config.on_request_headers_sent.append(_on_encode_headers_sent)
        async with aiohttp.ClientSession(
            timeout=aiohttp.ClientTimeout(
                total=envs.SGLANG_ENCODER_HTTP_TIMEOUT.get(),
                sock_connect=_ENCODE_CONNECT_TIMEOUT_S if self.dsv41_epd else None,
            ),
            trace_configs=[trace_config],
        ) as session:
            sent = [asyncio.Event() for _ in encode_requests]
            tasks = [
                asyncio.create_task(
                    self._post_encode_part(
                        session,
                        f"/{endpoint_encode}",
                        encode_request,
                        effective_urls,
                        dispatch=dispatch,
                        sent=part_sent,
                    )
                )
                for encode_request, part_sent in zip(encode_requests, sent)
            ]
            if dispatch is not None:
                await asyncio.gather(*(part_sent.wait() for part_sent in sent))
                dispatch.mark_routing_settled()

            responses = await asyncio.gather(*tasks, return_exceptions=True)
            # Dispatch only. The embedding never comes back through this call:
            # zmq_to_tokenizer is pushed to our PULL socket during /encode,
            # zmq_to_scheduler to the ports its ranks registered, and mooncake
            # by RDMA once those ranks have pulled sizes and driven /send.
            error = await _extract_encoder_error(
                responses, "HTTP request", f"req_id={req_id}", encode_requests
            )
            if error is None:
                return None
            return EncoderDispatchErrorReq(
                rid=req_id,
                error_msg=error[0],
                error_code=error[1],
            )

    async def _post_encode_part(
        self,
        session,
        endpoint: str,
        request: dict,
        effective_urls,
        *,
        dispatch: Optional[EncodeDispatch],
        sent: asyncio.Event,
    ):
        """POST one part. Only a connect failure, where the request never left
        this host, moves the part to another encoder; anything later could
        duplicate the encode."""
        try:
            while True:
                try:
                    return await session.post(
                        f"{effective_urls[request['encoder_idx']]}{endpoint}",
                        json=request,
                        trace_request_ctx=sent,
                    )
                except _CONNECT_ERRORS as error:
                    target = (
                        None
                        if dispatch is None
                        else dispatch.reroute(
                            request["part_idx"], request["encoder_idx"]
                        )
                    )
                    if target is None:
                        raise
                    logger.warning(
                        "Could not connect to encoder %s for %s (%s); "
                        "moving the part to %s",
                        effective_urls[request["encoder_idx"]],
                        request["req_id"],
                        error,
                        effective_urls[target],
                    )
                    request["encoder_idx"] = target
                    request["encoder_url"] = effective_urls[target]
        finally:
            sent.set()

    async def preprocess_meta(self, req_id, mm_data, parts, encode_urls):
        """POST each part to /preprocess_meta; reject bad inputs, otherwise
        return None on failure so a decode can still dispatch the encode."""
        mm_data_by_modality = {}
        for mm_item in mm_data:
            mm_data_by_modality.setdefault(mm_item.get("modality"), []).append(mm_item)
        meta_requests = [
            {
                "encoder_url": encode_urls[encoder_idx],
                "mm_items": [
                    _encoder_media_item(mm_item)
                    for mm_item in mm_data_by_modality[modality][item_start:item_end]
                ],
                "num_parts": len(parts),
                "part_idx": part_idx,
                "req_id": create_part_req_id(req_id, part_idx),
                "modality": modality.name,
            }
            for modality, part_idx, encoder_idx, item_start, item_end in parts
        ]
        async with _encoder_client_sessions.session(
            aiohttp.ClientTimeout(
                total=_META_TIMEOUT_S,
                sock_connect=(
                    _META_CONNECT_TIMEOUT_S
                    if self.dsv41_epd and dsv41_sm90_role() == "decode"
                    else None
                ),
            )
        ) as session:
            results = await asyncio.gather(
                *(
                    self._post_meta_part(session, request["encoder_url"], request)
                    for request in meta_requests
                )
            )
            metas = []
            for request, (meta, error) in zip(meta_requests, results):
                if error is not None:
                    meta, error = await self._retry_meta_part(
                        session, request, error, encode_urls, req_id
                    )
                if error is not None:
                    message, status = error
                    if status in _CLIENT_ERROR_STATUSES:
                        raise HTTPException(status_code=status, detail=message)
                    return None
                metas.append(meta)
            return metas

    async def _post_meta_part(self, session, url, request):
        """(meta, None) or (None, (message, status)) for one /preprocess_meta part."""
        try:
            # Reading the body releases the connection.
            resp = await session.post(f"{url}/preprocess_meta", json=request)
            if resp.status == 200:
                return await resp.json(), None
            try:
                message = (await resp.json()).get("message", "Unknown error")
            except Exception:
                message = await resp.text()
            return None, (
                message,
                int(_encoder_failure_status(resp, HTTPStatus.BAD_GATEWAY)),
            )
        except _CONNECT_ERRORS as e:  # Before TimeoutError: a connect timeout is one.
            if self.dsv41_epd:
                self.unreachable_encoders.mark(url)
            return None, (str(e), int(HTTPStatus.BAD_GATEWAY))
        except asyncio.TimeoutError:
            return None, ("preprocess_meta timeout", int(HTTPStatus.GATEWAY_TIMEOUT))
        except Exception as e:
            return None, (str(e), int(HTTPStatus.BAD_GATEWAY))

    async def _retry_meta_part(self, session, request, error, encode_urls, req_id):
        """Metadata comes from the part's own media, so any encoder can answer
        it: retry a failed part once on each other encoder before the caller's
        whole-request remote-encode fallback. Client errors are not retried."""
        failed = request["encoder_url"]
        logger.warning(
            "[%s] preprocess_meta part %d failed on %s (%s %s)",
            req_id,
            request["part_idx"],
            failed,
            error[1],
            error[0],
        )
        if error[1] in _CLIENT_ERROR_STATUSES:
            return None, error
        for url in encode_urls:
            if url == failed:
                continue
            meta, retry_error = await self._post_meta_part(session, url, request)
            if retry_error is None:
                logger.info(
                    "[%s] preprocess_meta part %d served by %s after retry",
                    req_id,
                    request["part_idx"],
                    url,
                )
                return meta, None
            error = retry_error
            if error[1] in _CLIENT_ERROR_STATUSES:
                break
        logger.error(
            "[%s] preprocess_meta part %d failed on every encoder: %s %s",
            req_id,
            request["part_idx"],
            error[1],
            error[0],
        )
        return None, error


class MMReceiverGrpc(MMReceiverBase):
    def __init__(
        self,
        server_args: ServerArgs,
        dtype: Optional[torch.dtype] = None,
        hf_config: Optional[PretrainedConfig] = None,
        scheduler: Optional["Scheduler"] = None,
        encode_urls: Optional[List[str]] = None,
    ):
        if get_disagg().encoder_transfer_backend == "mooncake":
            # The RDMA receive path (WaitingRDMARequest + /meta + /send) only
            # exists for HTTP encoders; gRPC has no RDMA-capable receive.
            raise NotImplementedError(
                "mooncake encoder_transfer_backend requires HTTP encoders; "
                "use zmq_to_scheduler / zmq_to_tokenizer with gRPC."
            )
        super().__init__(
            server_args,
            dtype=dtype,
            hf_config=hf_config,
            scheduler=scheduler,
            encode_urls=encode_urls,
        )

    # For zmq_to_scheduler
    def process_waiting_requests(self, recv_reqs):
        return self._process_waiting_requests(
            recv_reqs,
            WaitingZmqRequestGrpc,
            registration_runner=self.registration_runner,
        )

    async def encode(
        self,
        req_id,
        mm_data,
        embedding_port,
        endpoint_encode,
        num_items_assigned=None,
        encode_urls=None,
        time_stats_json=None,
        encoder_spans=None,
        dispatch: Optional[EncodeDispatch] = None,
    ):
        # time_stats_json is not sent: the gRPC EncodeRequest has no field for it.
        if dispatch is not None:
            # Parts never move here, and Encode waits for the scheduler copy.
            dispatch.mark_routing_settled()
        if not mm_data:
            return

        effective_urls = encode_urls if encode_urls is not None else self.encode_urls

        # gRPC currently only supports image; flatten new dict formats to simple lists
        if mm_data and isinstance(mm_data[0], dict):
            non_image = [
                item.get("modality")
                for item in mm_data
                if item.get("modality") != Modality.IMAGE
            ]
            if non_image:
                raise NotImplementedError(
                    f"gRPC encode only supports IMAGE modality, got: {non_image}"
                )
            img_data = [item.get("url") for item in mm_data]
        else:
            img_data = mm_data
        if isinstance(num_items_assigned, dict):
            num_items_assigned = list(num_items_assigned.values())[0]

        encode_requests = []
        if num_items_assigned is None:
            encode_idx = list(range(len(effective_urls)))
            random.shuffle(encode_idx)
            num_items_assigned = [
                (idx + len(img_data)) // len(effective_urls) for idx in encode_idx
            ]
        num_parts = sum(1 for x in num_items_assigned if x != 0)
        cum_num_items = 0
        cum_idx = 0
        for idx, assigned_num in enumerate(num_items_assigned):
            if assigned_num == 0:
                continue
            start = cum_num_items
            end = cum_num_items + assigned_num
            encode_requests.append(
                {
                    "encoder_idx": idx,
                    "mm_items": img_data[start:end],
                    "num_parts": num_parts,
                    "part_idx": cum_idx,
                    "req_id": req_id,
                    "prefill_host": self.host,
                    "embedding_port": embedding_port,
                }
            )
            cum_idx += 1
            cum_num_items += assigned_num

        grpc_tasks = [
            asyncio.to_thread(
                _grpc_encode_request,
                _grpc_target(effective_urls[encode_request["encoder_idx"]]),
                encode_request,
            )
            for encode_request in encode_requests
        ]
        await _gather_blocking_grpc_calls(grpc_tasks)


def _validate_transport_mode(transport_mode: str, encoder_urls):
    if transport_mode == "grpc":
        invalid_prefix = "http://"
        error_msg = (
            "EPD MMReceiver: grpc mode requires grpc:// encoder URLs. "
            "Set SGLANG_ENCODER_MM_RECEIVER_MODE=http for http:// URLs."
        )
    elif transport_mode == "http":
        invalid_prefix = "grpc://"
        error_msg = (
            "EPD MMReceiver: http mode requires http:// encoder URLs. "
            "Set SGLANG_ENCODER_MM_RECEIVER_MODE=grpc for grpc:// URLs."
        )
    else:
        return

    if any(url.startswith(invalid_prefix) for url in encoder_urls):
        raise ValueError(error_msg)


_MM_RECEIVER_BY_MODE = {
    "grpc": MMReceiverGrpc,
    "http": MMReceiverHTTP,
}


def create_mm_receiver(
    server_args: ServerArgs,
    dtype: Optional[torch.dtype] = None,
    hf_config: Optional[PretrainedConfig] = None,
    scheduler: Optional["Scheduler"] = None,
    transport_mode: Optional[str] = None,
    encode_urls: Optional[List[str]] = None,
):
    if transport_mode is None:
        transport_mode = envs.SGLANG_ENCODER_MM_RECEIVER_MODE.get()
        logger.debug(f"MMReceiver transport_mode from env: {transport_mode}")

    _validate_transport_mode(transport_mode, encode_urls or get_disagg().encoder_urls)
    logger.info(f"EPD MMReceiver: using transport_mode={transport_mode}")

    receiver_cls = _MM_RECEIVER_BY_MODE.get(transport_mode)
    if receiver_cls is None:
        raise ValueError(f"Unsupported transport_mode: {transport_mode}")
    return receiver_cls(
        server_args,
        dtype=dtype,
        hf_config=hf_config,
        scheduler=scheduler,
        encode_urls=encode_urls,
    )
