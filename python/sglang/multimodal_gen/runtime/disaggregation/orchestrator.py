# SPDX-License-Identifier: Apache-2.0
"""Central request router for disaggregated diffusion pipelines."""

import json
import logging
import threading
import time
from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import msgspec
import torch
import zmq
from transformers import AutoProcessor
from zmq.utils.monitor import recv_monitor_message

from sglang.multimodal_gen.configs.sample.sampling_params import SamplingParams
from sglang.multimodal_gen.runtime.disaggregation.dispatch_policy import (
    DispatchPolicy,
    PoolDispatcher,
    create_dispatch_policy,
)
from sglang.multimodal_gen.runtime.disaggregation.request_state import (
    RequestState,
    RequestTracker,
)
from sglang.multimodal_gen.runtime.disaggregation.roles import RoleType
from sglang.multimodal_gen.runtime.disaggregation.transport.codec import (
    send_tensors,
    unpack_tensors,
)
from sglang.multimodal_gen.runtime.disaggregation.transport.protocol import (
    TransferAllocMsg,
    TransferMsgType,
    TransferPushMsg,
    TransferReadyMsg,
    decode_transfer_msg,
    encode_transfer_msg,
    is_transfer_message,
)
from sglang.multimodal_gen.runtime.disaggregation.transport.request import (
    decode_single,
    encode_message,
    request_types,
)
from sglang.multimodal_gen.runtime.observability.metrics import init_metrics
from sglang.multimodal_gen.runtime.observability.perf_logger import (
    MemorySnapshot,
    RequestMetrics,
)
from sglang.multimodal_gen.runtime.pipelines_core.schedule_batch import (
    OutputBatch,
    Req,
)
from sglang.multimodal_gen.runtime.utils.common import get_zmq_socket
from sglang.multimodal_gen.runtime.utils.image_io import inline_local_image_paths

if TYPE_CHECKING:
    from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.glm_image import (
        GlmImageAR,
    )
    from sglang.multimodal_gen.runtime.server_args import ServerArgs

logger = logging.getLogger(__name__)


def _deserialize_request_metrics(data: dict | None) -> RequestMetrics | None:
    if data is None:
        return None

    metrics = RequestMetrics(request_id=data["request_id"])
    metrics.stages = data.get("stages", {})
    metrics.denoising_stages = set(data.get("denoising_stages", ()))
    metrics.steps = data.get("steps", [])
    metrics.total_duration_ms = data.get("total_duration_ms", 0.0)
    for name, snapshot in data.get("memory_snapshots", {}).items():
        metrics.memory_snapshots[name] = MemorySnapshot(
            allocated_mb=snapshot.get("allocated_mb", 0.0),
            reserved_mb=snapshot.get("reserved_mb", 0.0),
            peak_allocated_mb=snapshot.get("peak_allocated_mb", 0.0),
            peak_reserved_mb=snapshot.get("peak_reserved_mb", 0.0),
            peak_host_anon_mb=snapshot.get("peak_host_anon_mb", 0.0),
        )
    return metrics


@dataclass
class _GlmDistributedRequest:
    """Track one client request as it moves from AR to a denoiser."""

    client_request_id: str
    req: Req
    enqueue_time: float
    worker_idx: int | None = None


@dataclass
class _GlmDistributedModeState:
    """State used only by the GLM external-AR distributed topology."""

    server_args: "ServerArgs"
    ar_stage: "GlmImageAR"
    executor: ThreadPoolExecutor
    denoiser_worker_available: list[bool]
    pending_ar_requests: deque[_GlmDistributedRequest] = field(default_factory=deque)
    pending_denoiser_requests: deque[_GlmDistributedRequest] = field(
        default_factory=deque
    )
    denoiser_requests: dict[str, _GlmDistributedRequest] = field(default_factory=dict)
    active_ar_batch: tuple[Future, list[_GlmDistributedRequest]] | None = None


@dataclass
class _EncoderTTAEntry:
    request_id: str
    client_identity: bytes
    payload: bytes


@dataclass
class _TransferRequestState:
    sender_role: RoleType = RoleType.ENCODER
    receiver_role: RoleType = RoleType.DENOISER
    data_size: int = 0
    manifest: dict = None
    scalar_fields: dict = None
    receiver_session_id: str = ""
    receiver_pool_ptr: int = 0
    receiver_slot_offset: int = 0
    sender_instance: int = -1
    receiver_instance: int = -1
    prealloc_slot_id: int | None = None

    def __post_init__(self):
        if self.manifest is None:
            self.manifest = {}
        if self.scalar_fields is None:
            self.scalar_fields = {}


@dataclass
class _RoleTTAEntry:
    request_id: str
    transfer_state: _TransferRequestState | None = None


class _RolePool(msgspec.Struct):
    endpoints: list[str]
    result_endpoint: str
    free_slots: list[int]
    peers: dict[int, dict]
    queue: deque
    policy: DispatchPolicy
    waiting: RequestState
    running: RequestState
    done: RequestState
    pushes: list = []


class DiffusionServer:
    """Global pipeline orchestrator for N:M:K disaggregated diffusion.

    Capacity-aware dispatch with FreeBufferSlots per instance and TTA queues.
    """

    def __init__(
        self,
        frontend_endpoint: str,
        encoder_work_endpoints: list[str],
        denoiser_work_endpoints: list[str],
        decoder_work_endpoints: list[str],
        encoder_result_endpoint: str,
        denoiser_result_endpoint: str,
        decoder_result_endpoint: str,
        dispatch_policy_name: str = "round_robin",
        timeout_s: float = 600.0,
        encoder_capacity: int = 4,
        denoiser_capacity_per_worker: int = 2,
        decoder_capacity: int = 4,
        server_args=None,
        glm_distributed_mode_enabled: bool = False,
        prompt_encoder_work_endpoints: list[str] | None = None,
        image_encoder_work_endpoints: list[str] | None = None,
        prompt_encoder_result_endpoint: str | None = None,
        image_encoder_result_endpoint: str | None = None,
        encoder_decoder_work_endpoints: list[str] | None = None,
        encoder_decoder_result_endpoint: str | None = None,
        sampling_params_cls: type = SamplingParams,
    ):
        self._request_types = request_types(sampling_params_cls)
        combined_ed = bool(encoder_decoder_work_endpoints)
        split_encoding = bool(
            prompt_encoder_work_endpoints or image_encoder_work_endpoints
        )
        if combined_ed:
            if (
                encoder_work_endpoints
                or decoder_work_endpoints
                or split_encoding
                or glm_distributed_mode_enabled
            ):
                raise ValueError(
                    "Combined --encoder-decoder-urls cannot be combined with "
                    "--encoder-urls, --decoder-urls, split encoders, or GLM distributed mode"
                )
            if not encoder_decoder_result_endpoint:
                raise ValueError(
                    "Combined encoder_decoder mode requires encoder_decoder_result_endpoint"
                )
            encoder_work_endpoints = list(encoder_decoder_work_endpoints)
            decoder_work_endpoints = list(encoder_decoder_work_endpoints)
        if split_encoding:
            if encoder_work_endpoints or glm_distributed_mode_enabled:
                raise ValueError(
                    "Split encoders cannot be combined with --encoder-urls or GLM distributed mode"
                )
            if not all(
                (
                    prompt_encoder_work_endpoints,
                    image_encoder_work_endpoints,
                    prompt_encoder_result_endpoint,
                    image_encoder_result_endpoint,
                )
            ):
                raise ValueError(
                    "Split encoding requires both prompt and image encoder pools and result endpoints"
                )
            encoder_work_endpoints = prompt_encoder_work_endpoints
            encoder_result_endpoint = prompt_encoder_result_endpoint
        self._combined_ed = combined_ed
        self._encoder_decoder_result_endpoint = encoder_decoder_result_endpoint
        self._frontend_endpoint = frontend_endpoint

        self._num_encoders = len(encoder_work_endpoints)
        self._num_denoisers = len(denoiser_work_endpoints)
        self._num_decoders = len(decoder_work_endpoints)
        self._timeout_s = timeout_s

        self._tracker = RequestTracker(
            init_metrics(server_args, role="server")
            if server_args is not None
            else None
        )
        self._dispatcher = PoolDispatcher(
            num_encoders=max(1, self._num_encoders),
            num_denoisers=self._num_denoisers,
            num_decoders=max(1, self._num_decoders),
            policy_name=dispatch_policy_name,
        )

        self._context = zmq.Context(io_threads=2)
        self._running = False
        self._ready = threading.Event()
        self._startup_error: Exception | None = None
        self._thread: threading.Thread | None = None

        self._pending: dict[str, bytes] = {}  # request_id -> client ZMQ identity
        self._lock = threading.Lock()

        # FreeBufferSlots per instance
        self._encoder_free_slots = [encoder_capacity] * self._num_encoders
        self._denoiser_free_slots = [denoiser_capacity_per_worker] * self._num_denoisers
        self._decoder_free_slots = [decoder_capacity] * self._num_decoders

        # TTA queues per role type
        self._encoder_tta: deque[_EncoderTTAEntry] = deque()
        self._denoiser_tta: deque[_RoleTTAEntry] = deque()
        self._decoder_tta: deque[_RoleTTAEntry] = deque()

        self._glm_distributed_state: _GlmDistributedModeState | None = None

        if glm_distributed_mode_enabled:
            from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.glm_image import (
                GlmImageAR,
            )

            processor = AutoProcessor.from_pretrained(
                server_args.model_path, subfolder="processor"
            )
            self._glm_distributed_state = _GlmDistributedModeState(
                server_args=server_args,
                ar_stage=GlmImageAR(processor=processor, vision_language_encoder=None),
                executor=ThreadPoolExecutor(
                    max_workers=1, thread_name_prefix="glm-distributed-ar"
                ),
                denoiser_worker_available=[False] * self._num_denoisers,
            )
        self._transfer_state: dict[str, _TransferRequestState] = {}

        # Per-instance registration: instance_idx -> {session_id, pool_ptr, pool_size}
        # Keyed by the same index used to build the PUSH work-socket list
        # (i.e. the index into --encoder/denoiser/decoder-urls). The index is
        # resolved from the registering instance's work_endpoint so the control
        # plane (work PUSH) and the data plane (RDMA session_id / pool_ptr /
        # preallocated slots) stay consistent regardless of startup order.
        self._encoder_peers: dict[int, dict] = {}
        self._denoiser_peers: dict[int, dict] = {}
        self._decoder_peers: dict[int, dict] = (
            self._encoder_peers if combined_ed else {}
        )

        # Split encoding adds one hop to the existing bounded transfer pipeline.
        self._input_role = (
            RoleType.PROMPT_ENCODER if split_encoding else RoleType.ENCODER
        )
        self._pools = {
            self._input_role: _RolePool(
                encoder_work_endpoints,
                encoder_result_endpoint,
                self._encoder_free_slots,
                self._encoder_peers,
                self._encoder_tta,
                self._dispatcher.encoder_policy,
                RequestState.ENCODER_WAITING,
                RequestState.ENCODER_RUNNING,
                RequestState.ENCODER_DONE,
            ),
            RoleType.DENOISER: _RolePool(
                denoiser_work_endpoints,
                denoiser_result_endpoint,
                self._denoiser_free_slots,
                self._denoiser_peers,
                self._denoiser_tta,
                self._dispatcher.denoiser_policy,
                RequestState.DENOISING_WAITING,
                RequestState.DENOISING_RUNNING,
                RequestState.DENOISING_DONE,
            ),
            RoleType.DECODER: _RolePool(
                decoder_work_endpoints,
                decoder_result_endpoint,
                self._decoder_free_slots,
                self._decoder_peers,
                self._decoder_tta,
                self._dispatcher.decoder_policy,
                RequestState.DECODER_WAITING,
                RequestState.DECODER_RUNNING,
                RequestState.DONE,
            ),
        }
        if split_encoding:
            self._pools[RoleType.IMAGE_ENCODER] = _RolePool(
                image_encoder_work_endpoints,
                image_encoder_result_endpoint,
                [encoder_capacity] * len(image_encoder_work_endpoints),
                {},
                deque(),
                create_dispatch_policy(
                    dispatch_policy_name, len(image_encoder_work_endpoints)
                ),
                RequestState.IMAGE_ENCODER_WAITING,
                RequestState.IMAGE_ENCODER_RUNNING,
                RequestState.IMAGE_ENCODER_DONE,
            )
        self._role_order = [self._input_role]
        if split_encoding:
            self._role_order.append(RoleType.IMAGE_ENCODER)
        self._role_order.extend((RoleType.DENOISER, RoleType.DECODER))
        self._assignments: dict[str, dict[RoleType, int]] = {}

    @property
    def is_alive(self) -> bool:
        return self._running and self._thread is not None and self._thread.is_alive()

    def start(self) -> None:
        if self._running:
            return
        self._ready.clear()
        self._startup_error = None
        self._running = True
        self._thread = threading.Thread(
            target=self._event_loop,
            name="DiffusionServer",
            daemon=True,
        )
        self._thread.start()
        logger.info(
            "DiffusionServer started: frontend=%s, "
            "%d encoder(s), %d denoiser(s), %d decoder(s), policy=%s, "
            "capacity=(%d/%d/%d)",
            self._frontend_endpoint,
            self._num_encoders,
            self._num_denoisers,
            self._num_decoders,
            type(self._dispatcher.encoder_policy).__name__,
            self._encoder_free_slots[0] if self._encoder_free_slots else 0,
            self._denoiser_free_slots[0] if self._denoiser_free_slots else 0,
            self._decoder_free_slots[0] if self._decoder_free_slots else 0,
        )

    def wait_ready(self, timeout: float = 30.0) -> bool:
        """Wait for bound sockets, propagating initialization errors to the caller."""
        if not self._ready.wait(timeout=timeout):
            return False
        if self._startup_error is not None:
            raise RuntimeError(
                "DiffusionServer failed to bind sockets"
            ) from self._startup_error
        return True

    def stop(self) -> None:
        self._running = False
        if self._thread is not None:
            self._thread.join(timeout=5.0)
            self._thread = None
        if self._glm_distributed_state is not None:
            self._glm_distributed_state.executor.shutdown(
                wait=False, cancel_futures=True
            )

    def _event_loop(self) -> None:
        try:
            self._run_event_loop()
        except Exception as error:
            self._startup_error = error
            logger.exception("DiffusionServer socket initialization failed")
        finally:
            self._running = False
            self._context.destroy(linger=0)
            self._ready.set()

    def _run_event_loop(self) -> None:
        # Peers connect to the configured endpoints, so never move to another port.
        frontend, _ = get_zmq_socket(
            self._context,
            zmq.ROUTER,
            self._frontend_endpoint,
            bind=True,
            same_port=True,
        )

        poller = zmq.Poller()
        poller.register(frontend, zmq.POLLIN)
        result_roles = {}
        all_sockets = [frontend]
        # bind fixed listeners before outbound connections can claim their ports
        if self._combined_ed:
            ed_result, _ = get_zmq_socket(
                self._context,
                zmq.PULL,
                self._encoder_decoder_result_endpoint,
                bind=True,
                same_port=True,
                use_peer_policy=True,
            )
            poller.register(ed_result, zmq.POLLIN)
            result_roles[ed_result] = RoleType.ENCODER_DECODER
            all_sockets.append(ed_result)
        for role, pool in self._pools.items():
            if self._combined_ed and role in (RoleType.ENCODER, RoleType.DECODER):
                continue
            result, _ = get_zmq_socket(
                self._context,
                zmq.PULL,
                pool.result_endpoint,
                bind=True,
                same_port=True,
                use_peer_policy=True,
            )
            poller.register(result, zmq.POLLIN)
            result_roles[result] = role
            all_sockets.append(result)

        for role, pool in self._pools.items():
            if self._combined_ed and role == RoleType.DECODER:
                # Share PUSH sockets and result PULL socket with the co-located ENCODER pool.
                pool.pushes.extend(self._pools[RoleType.ENCODER].pushes)
                continue
            for endpoint in pool.endpoints:
                sock, _ = get_zmq_socket(
                    self._context, zmq.PUSH, endpoint, bind=False, use_peer_policy=True
                )
                pool.pushes.append(sock)
            all_sockets.extend(pool.pushes)

        self._encoder_pushes = self._pools[self._input_role].pushes
        self._denoiser_pushes = self._pools[RoleType.DENOISER].pushes
        denoiser_monitors: list[zmq.Socket] = []
        for sock in self._denoiser_pushes:
            if self._glm_distributed_state is not None:
                denoiser_monitors.append(
                    sock.get_monitor_socket(
                        events=zmq.EVENT_CONNECTED | zmq.EVENT_DISCONNECTED
                    )
                )

        for monitor in denoiser_monitors:
            poller.register(monitor, zmq.POLLIN)
        self._frontend = frontend

        self._ready.set()

        all_sockets.extend(denoiser_monitors)

        try:
            while self._running:
                events = dict(poller.poll(timeout=10))

                self._handle_timeouts()

                if frontend in events:
                    self._handle_client_request(frontend)

                for result_pull, role in result_roles.items():
                    if result_pull in events:
                        self._handle_role_result(result_pull, role)

                for worker_idx, monitor in enumerate(denoiser_monitors):
                    if monitor in events:
                        self._handle_glm_denoiser_monitor_event(worker_idx, monitor)

                if self._glm_distributed_state is not None:
                    self._process_glm_ar_batch_result_if_ready()
                    self._dispatch_glm_ar_batch_if_ready()
                    self._dispatch_glm_denoiser_requests_if_ready()
                else:
                    self._drain_all_queues()

        except Exception:
            logger.exception("DiffusionServer event loop error")
        finally:
            for sock in all_sockets:
                sock.close()

    def _handle_role_result(self, result_pull: zmq.Socket, role: RoleType) -> None:
        try:
            frames = result_pull.recv_multipart(zmq.NOBLOCK, copy=True)
        except zmq.Again:
            return

        if is_transfer_message(frames):
            self._handle_transfer_result(frames, role)
            return

        # a bad result belongs to one request, not the whole routing loop
        try:
            tensor_fields, scalar_fields = unpack_tensors(frames, device="cpu")
        except Exception as error:
            logger.warning("DiffusionServer: invalid %s result: %s", role.value, error)
            tensor_fields = {}
            scalar_fields = {
                "request_id": self._extract_request_id(frames),
                "error": f"Invalid {role.value} result: {error}",
            }
        if (
            not isinstance(scalar_fields, dict)
            or not isinstance(scalar_fields.get("request_id"), str)
            or not scalar_fields["request_id"]
        ):
            logger.warning("DiffusionServer: %s result without request_id", role.value)
            return

        if self._glm_distributed_state is not None and role == RoleType.DENOISER:
            self._handle_glm_denoiser_result(tensor_fields, scalar_fields)
        elif role == RoleType.ENCODER_DECODER:
            request_id = scalar_fields["request_id"]
            if scalar_fields.get(
                "_disagg_error"
            ) and RoleType.DECODER not in self._assignments.get(request_id, {}):
                self._handle_role_error(scalar_fields, RoleType.ENCODER)
            else:
                self._handle_decoder_result(tensor_fields, scalar_fields)
        elif role == RoleType.DECODER:
            self._handle_decoder_result(tensor_fields, scalar_fields)
        else:
            # Non-transfer frames from encoder/denoiser are error results
            # sent via send_tensors (e.g., _disagg_error).
            self._handle_role_error(scalar_fields, role)

    def _handle_role_error(self, scalar_fields: dict, role: RoleType) -> None:
        """Handle non-transfer error results from encoder/denoiser roles."""
        request_id = scalar_fields["request_id"]
        disagg_error = scalar_fields.get("_disagg_error") or scalar_fields.get("error")

        if disagg_error:
            self._recycle_prealloc_slot(self._transfer_state.get(request_id), role)
            logger.error(
                "DiffusionServer: %s error for %s: %s",
                role.value,
                request_id,
                disagg_error,
            )
            self._complete_with_error(request_id, f"{role.value} error: {disagg_error}")
        else:
            logger.warning(
                "DiffusionServer: non-transfer frames from %s for %s without error",
                role.value,
                request_id,
            )

    def _handle_client_request(self, frontend: zmq.Socket) -> None:
        try:
            parts = frontend.recv_multipart(zmq.NOBLOCK)
        except zmq.Again:
            return

        if len(parts) < 3:
            return

        client_identity = parts[0]
        payload = parts[-1]

        try:
            req = decode_single(payload, self._request_types)
            if not isinstance(req, Req):
                # preserve the lightweight ping response
                frontend.send_multipart(
                    [client_identity, b"", encode_message({"status": "ignored"})],
                    zmq.NOBLOCK,
                )
                return
            if req.request_id is None:
                req.request_id = f"ds-{time.monotonic_ns()}"
                payload = encode_message([req])
            request_id = req.request_id
            if not isinstance(request_id, str) or not request_id:
                raise ValueError("request_id must be a nonempty string")
            self._tracker.submit(request_id, is_warmup=req.is_warmup)
        except Exception as error:
            logger.warning("DiffusionServer: rejected request: %s", error)
            # reply to this client without completing a different request with
            # the same ID or leaving a REQ socket waiting forever
            try:
                frontend.send_multipart(
                    [
                        client_identity,
                        b"",
                        encode_message(OutputBatch(error=str(error))),
                    ],
                    zmq.NOBLOCK,
                )
            except zmq.ZMQError:
                logger.warning("DiffusionServer: failed to send request rejection")
            return

        with self._lock:
            self._pending[request_id] = client_identity

        try:
            self._tracker.transition(request_id, RequestState.ENCODER_WAITING)
        except ValueError:
            pass
        if self._glm_distributed_state is not None:
            if (
                not isinstance(req.prompt, str)
                or getattr(req, "image_path", None) is not None
            ):
                self._complete_with_error(
                    request_id,
                    "GLM distributed mode supports one text prompt without image input",
                )
                return
            now = time.monotonic()
            self._glm_distributed_state.pending_ar_requests.append(
                _GlmDistributedRequest(request_id, req, now)
            )
            return

        if self._input_role == RoleType.PROMPT_ENCODER and req.image_path:
            # HTTP uploads belong to the head's filesystem, not the GPU workers'.
            try:
                req.image_path = inline_local_image_paths(req.image_path)
                payload = encode_message([req])
            except OSError as error:
                self._complete_with_error(
                    request_id, f"Cannot read reference image: {error}"
                )
                return

        self._encoder_tta.append(
            _EncoderTTAEntry(
                request_id=request_id,
                client_identity=client_identity,
                payload=payload,
            )
        )
        logger.debug(
            "DiffusionServer: queued %s to encoder_tta",
            request_id,
        )

    def _dispatch_glm_ar_batch_if_ready(self) -> None:
        """Dispatch one compatible batch to the external AR server."""
        state = self._glm_distributed_state
        assert state is not None
        if state.active_ar_batch is not None or not state.pending_ar_requests:
            return

        base = state.pending_ar_requests[0]
        mode = state.server_args.batching_mode
        batch_max_size = (
            state.server_args.batching_max_size
            if base.req.allows_dynamic_batching(mode)
            else 1
        )
        indices = [0]
        output_slots = max(1, int(base.req.num_outputs_per_prompt or 1))
        for index in range(1, len(state.pending_ar_requests)):
            if output_slots >= batch_max_size:
                break
            candidate = state.pending_ar_requests[index]
            if not candidate.req.allows_dynamic_batching(mode):
                continue
            if (base.req.height, base.req.width) == (
                candidate.req.height,
                candidate.req.width,
            ):
                candidate_outputs = max(
                    1, int(candidate.req.num_outputs_per_prompt or 1)
                )
                if output_slots + candidate_outputs > batch_max_size:
                    continue
                indices.append(index)
                output_slots += candidate_outputs

        waited = time.monotonic() - base.enqueue_time
        batch_delay_s = state.server_args.batching_delay_ms / 1000.0
        if output_slots < batch_max_size and waited < batch_delay_s:
            return

        requests = [state.pending_ar_requests[index] for index in indices]
        for index in reversed(indices):
            del state.pending_ar_requests[index]

        for request in requests:
            try:
                self._tracker.transition(
                    request.client_request_id, RequestState.ENCODER_RUNNING
                )
            except ValueError:
                pass
        state.active_ar_batch = (
            state.executor.submit(
                state.ar_stage.generate_and_assign_prior_tokens,
                [request.req for request in requests],
                state.server_args,
                device=torch.device("cpu"),
            ),
            requests,
        )
        logger.info(
            "GLM distributed AR dispatched batch size=%d requests, %d outputs",
            len(requests),
            output_slots,
        )

    def _process_glm_ar_batch_result_if_ready(self) -> None:
        """Move a completed AR batch into the denoiser dispatch queue."""
        state = self._glm_distributed_state
        assert state is not None
        active_batch = state.active_ar_batch
        if active_batch is None or not active_batch[0].done():
            return
        future, requests = active_batch
        state.active_ar_batch = None
        try:
            future.result()
        except Exception as error:
            for request in requests:
                self._complete_with_error(
                    request.client_request_id, f"GLM AR error: {error}"
                )
            return

        group_id = f"glm-distributed::{time.monotonic_ns()}"
        for request_index, request in enumerate(requests):
            if self._tracker.get(request.client_request_id) is None:
                continue
            try:
                self._tracker.transition(
                    request.client_request_id, RequestState.ENCODER_DONE
                )
                self._tracker.transition(
                    request.client_request_id, RequestState.DENOISING_WAITING
                )
            except ValueError:
                pass
            denoiser_req = request.req
            denoiser_req.request_id = f"{group_id}::request::{request_index}"
            state.denoiser_requests[denoiser_req.request_id] = request
            state.pending_denoiser_requests.append(request)

    def _dispatch_glm_denoiser_requests_if_ready(self) -> None:
        """Dispatch AR-complete requests to available denoisers.

        Each GLM denoiser accepts one request at a time. Dispatch continues until
        either the pending queue is empty or every connected worker is busy.
        """
        from sglang.multimodal_gen.runtime.disaggregation.scheduler_mixin import (
            extract_transfer_fields,
        )

        state = self._glm_distributed_state
        assert state is not None
        while state.pending_denoiser_requests:
            available_slots = [
                slots if state.denoiser_worker_available[index] else 0
                for index, slots in enumerate(self._denoiser_free_slots)
            ]
            worker_idx = self._dispatcher.select_denoiser_with_capacity(available_slots)
            if worker_idx is None:
                return
            request = state.pending_denoiser_requests.popleft()
            self._denoiser_free_slots[worker_idx] -= 1
            request.worker_idx = worker_idx
            tensor_fields, scalar_fields = extract_transfer_fields(request.req)
            scalar_fields["request_id"] = request.req.request_id
            send_tensors(
                self._denoiser_pushes[worker_idx], tensor_fields, scalar_fields
            )
            try:
                self._tracker.transition(
                    request.client_request_id,
                    RequestState.DENOISING_RUNNING,
                    denoiser_instance=worker_idx,
                )
            except ValueError:
                pass
            logger.debug(
                "GLM distributed mode dispatched request with %d output(s) "
                "to denoiser[%d]",
                request.req.num_outputs_per_prompt,
                worker_idx,
            )

    def _handle_glm_denoiser_monitor_event(
        self, worker_idx: int, monitor: zmq.Socket
    ) -> None:
        """Update dispatch eligibility when a denoiser connects or disconnects."""
        state = self._glm_distributed_state
        assert state is not None
        event = recv_monitor_message(monitor, flags=zmq.NOBLOCK)["event"]
        if event == zmq.EVENT_DISCONNECTED:
            state.denoiser_worker_available[worker_idx] = False
            self._denoiser_free_slots[worker_idx] = 0
            replayed_requests = [
                request
                for request in state.denoiser_requests.values()
                if request.worker_idx == worker_idx
            ]
            for request in replayed_requests:
                request.worker_idx = None
                try:
                    self._tracker.transition(
                        request.client_request_id, RequestState.DENOISING_WAITING
                    )
                except ValueError:
                    pass
            state.pending_denoiser_requests.extendleft(reversed(replayed_requests))
            logger.warning(
                "GLM denoiser[%d] disconnected; requeued %d request(s)",
                worker_idx,
                len(replayed_requests),
            )
        elif event == zmq.EVENT_CONNECTED:
            registered = worker_idx in self._denoiser_peers
            state.denoiser_worker_available[worker_idx] = True
            if not any(
                request.worker_idx == worker_idx
                for request in state.denoiser_requests.values()
            ):
                self._denoiser_free_slots[worker_idx] = 1
            logger.info(
                "GLM denoiser[%d] connected (registered=%s)",
                worker_idx,
                registered,
            )

    def _handle_glm_denoiser_result(
        self, tensor_fields: dict, scalar_fields: dict
    ) -> None:
        """Return decoded denoiser output to the originating HTTP request."""
        state = self._glm_distributed_state
        assert state is not None
        denoiser_request_id = scalar_fields.get("request_id")
        request = state.denoiser_requests.pop(denoiser_request_id, None)
        if request is None:
            logger.warning(
                "Unknown GLM distributed denoiser result: %s", denoiser_request_id
            )
            return
        if request.worker_idx is not None:
            self._denoiser_free_slots[request.worker_idx] = 1

        error = scalar_fields.get("error")
        output = tensor_fields.get("output")
        if output is None and not error:
            error = "GLM distributed denoiser returned no output"
        total = max(1, int(request.req.num_outputs_per_prompt or 1))
        output_size = len(output) if output is not None else None
        if output_size is not None and output_size != total:
            error = (
                f"GLM distributed output size mismatch: got {output_size}, "
                f"expected {total}"
            )
            output = None
        result = OutputBatch(
            output=output,
            error=error,
            metrics=_deserialize_request_metrics(scalar_fields.get("metrics")),
            metrics_list=[
                _deserialize_request_metrics(metrics)
                for metrics in scalar_fields.get("metrics_list", [])
            ]
            or None,
            peak_memory_mb=scalar_fields.get("peak_memory_mb", 0.0),
            usage=scalar_fields.get("usage"),
        )
        with self._lock:
            identity = self._pending.pop(request.client_request_id, None)
        if identity is not None:
            self._frontend.send_multipart([identity, b"", encode_message(result)])
        try:
            self._tracker.transition(
                request.client_request_id, RequestState.DENOISING_DONE
            )
            self._tracker.transition(
                request.client_request_id,
                RequestState.FAILED if error else RequestState.DONE,
                error=error,
            )
        except ValueError:
            pass
        self._tracker.remove(request.client_request_id)

    def _handle_decoder_result(self, tensor_fields: dict, scalar_fields: dict) -> None:
        request_id = scalar_fields["request_id"]
        logger.debug("DiffusionServer: decoder result %s", request_id)
        self._release_assignment(request_id, RoleType.DECODER)
        self._assignments.pop(request_id, None)
        p2p = self._transfer_state.get(request_id)
        self._recycle_prealloc_slot(p2p, RoleType.DECODER)

        output_batch = OutputBatch(
            output=tensor_fields.get("output"),
            audio=tensor_fields.get("audio"),
            audio_sample_rate=scalar_fields.get("audio_sample_rate"),
            error=scalar_fields.get("error"),
        )
        if (
            output_batch.output is None
            and output_batch.audio is None
            and not output_batch.error
        ):
            output_batch.error = "Decoder returned no output"

        try:
            if output_batch.error:
                self._tracker.transition(
                    request_id, RequestState.FAILED, error=output_batch.error
                )
            else:
                self._tracker.transition(request_id, RequestState.DONE)
        except ValueError:
            pass

        with self._lock:
            client_identity = self._pending.pop(request_id, None)

        if client_identity is None:
            logger.warning(
                "DiffusionServer: no pending client for decoder result %s",
                request_id,
            )
            self._tracker.remove(request_id)
            return

        try:
            self._frontend.send_multipart(
                [client_identity, b"", encode_message(output_batch)]
            )
        except zmq.ZMQError as e:
            logger.error(
                "DiffusionServer: failed to send result for %s: %s",
                request_id,
                e,
            )

        logger.debug("DiffusionServer: returned result for %s", request_id)
        self._transfer_state.pop(request_id, None)
        self._tracker.remove(request_id)

    def _dispatch_to_encoder(
        self, request_id: str, payload: bytes, encoder_idx: int
    ) -> None:
        self._encoder_free_slots[encoder_idx] -= 1
        self._assignments.setdefault(request_id, {})[self._input_role] = encoder_idx

        try:
            self._tracker.transition(
                request_id,
                RequestState.ENCODER_RUNNING,
                encoder_instance=encoder_idx,
            )
        except ValueError:
            pass

        self._encoder_pushes[encoder_idx].send_multipart(
            [request_id.encode("utf-8"), payload]
        )
        logger.debug(
            "DiffusionServer: dispatched %s to encoder[%d] (free=%d)",
            request_id,
            encoder_idx,
            self._encoder_free_slots[encoder_idx],
        )

    def _drain_all_queues(self) -> None:
        self._drain_encoder_tta()
        for role in self._role_order[1:]:
            self._drain_transfer_queue(role)

    def _drain_encoder_tta(self) -> None:
        while self._encoder_tta:
            idx = self._dispatcher.select_encoder_with_capacity(
                self._encoder_free_slots
            )
            if idx is None:
                break
            entry = self._encoder_tta.popleft()
            if self._tracker.get(entry.request_id) is None:
                continue
            self._dispatch_to_encoder(entry.request_id, entry.payload, idx)

    def _drain_transfer_queue(self, role: RoleType) -> None:
        pool = self._pools[role]
        while pool.queue:
            idx = pool.policy.select_with_capacity(pool.free_slots)
            if idx is None:
                break
            entry = pool.queue.popleft()
            if self._tracker.get(entry.request_id) is None:
                continue
            self._transfer_dispatch_to_receiver(
                entry.request_id, entry.transfer_state, idx, role
            )

    def _extract_request_id(self, frames: list) -> str | None:
        try:
            metadata = json.loads(frames[0])
        except (ValueError, IndexError, TypeError):
            return None
        if not isinstance(metadata, dict):
            return None
        scalar_fields = metadata.get("scalar_fields")
        if not isinstance(scalar_fields, dict):
            return None
        request_id = scalar_fields.get("request_id")
        return request_id if isinstance(request_id, str) and request_id else None

    def _complete_with_error(self, request_id: str, error_msg: str) -> None:
        logger.error("DiffusionServer: %s — %s", request_id, error_msg)

        for role in list(self._assignments.get(request_id, {})):
            self._release_assignment(request_id, role)
        self._assignments.pop(request_id, None)
        self._transfer_state.pop(request_id, None)

        try:
            self._tracker.transition(request_id, RequestState.FAILED, error=error_msg)
        except ValueError:
            pass

        with self._lock:
            client_identity = self._pending.pop(request_id, None)

        if client_identity is None:
            self._tracker.remove(request_id)
            return

        error_batch = OutputBatch(error=error_msg)
        try:
            self._frontend.send_multipart(
                [client_identity, b"", encode_message(error_batch)]
            )
        except zmq.ZMQError as e:
            logger.error(
                "DiffusionServer: failed to send error for %s: %s",
                request_id,
                e,
            )

        self._tracker.remove(request_id)

    def _handle_timeouts(self) -> None:
        timed_out = self._tracker.find_timed_out(self._timeout_s)
        for request_id in timed_out:
            # Free the slot for the timed-out request
            record = self._tracker.get(request_id)
            if record:
                self._free_slot_for_record(record)

            self._complete_with_error(
                request_id,
                f"DiffusionServer timeout: request {request_id} "
                f"not completed within {self._timeout_s}s",
            )

        if timed_out:
            timed_set = set(timed_out)
            for pool in self._pools.values():
                remaining = [e for e in pool.queue if e.request_id not in timed_set]
                pool.queue.clear()
                pool.queue.extend(remaining)
            if self._glm_distributed_state is not None:
                state = self._glm_distributed_state
                state.pending_ar_requests = deque(
                    request
                    for request in state.pending_ar_requests
                    if request.client_request_id not in timed_set
                )
                state.pending_denoiser_requests = deque(
                    request
                    for request in state.pending_denoiser_requests
                    if request.client_request_id not in timed_set
                )
                for denoiser_request_id, request in list(
                    state.denoiser_requests.items()
                ):
                    if request.client_request_id in timed_set:
                        state.denoiser_requests.pop(denoiser_request_id)
                        if request.worker_idx is not None:
                            self._denoiser_free_slots[request.worker_idx] = 1

    def _free_slot_for_record(self, record) -> None:
        if self._glm_distributed_state is None:
            for role in list(self._assignments.get(record.request_id, {})):
                self._release_assignment(record.request_id, role)
            return
        if (
            record.state in (RequestState.ENCODER_RUNNING, RequestState.ENCODER_DONE)
            and record.encoder_instance is not None
        ):
            self._encoder_free_slots[record.encoder_instance] += 1
        if (
            record.state
            in (RequestState.DENOISING_RUNNING, RequestState.DENOISING_DONE)
            and record.denoiser_instance is not None
        ):
            self._denoiser_free_slots[record.denoiser_instance] += 1
        if (
            record.state == RequestState.DECODER_RUNNING
            and record.decoder_instance is not None
        ):
            self._decoder_free_slots[record.decoder_instance] += 1

    def _release_assignment(self, request_id: str, role: RoleType) -> None:
        assignments = self._assignments.get(request_id, {})
        index = assignments.pop(role, None)
        if index is not None:
            self._pools[role].free_slots[index] += 1

    def _handle_transfer_result(self, frames: list, role: RoleType) -> None:
        try:
            msg = decode_transfer_msg(frames)
        except Exception as e:
            logger.error("DiffusionServer: failed to decode transfer message: %s", e)
            return

        msg_type = msg.get("msg_type")

        if msg_type == TransferMsgType.REGISTER:
            self._handle_transfer_register(msg)
        elif msg_type == TransferMsgType.STAGED:
            effective_role = (
                RoleType.ENCODER if role == RoleType.ENCODER_DECODER else role
            )
            self._handle_transfer_staged(msg, effective_role)
        elif msg_type == TransferMsgType.ALLOCATED:
            effective_role = (
                RoleType.DECODER if role == RoleType.ENCODER_DECODER else role
            )
            self._handle_transfer_allocated(msg, effective_role)
        elif msg_type == TransferMsgType.PUSHED:
            effective_role = (
                RoleType.ENCODER if role == RoleType.ENCODER_DECODER else role
            )
            self._handle_transfer_pushed(msg, effective_role)
        elif msg_type == TransferMsgType.DONE:
            effective_role = (
                RoleType.DECODER if role == RoleType.ENCODER_DECODER else role
            )
            self._handle_transfer_done(msg, effective_role)
        else:
            logger.warning("DiffusionServer: unknown transfer msg_type=%s", msg_type)

    def _handle_transfer_register(self, msg: dict) -> None:
        try:
            role = RoleType.from_string(msg.get("role", ""))
        except ValueError:
            logger.warning(
                "DiffusionServer transfer: unknown role in register: %s",
                msg.get("role"),
            )
            return

        work_endpoint = msg.get("work_endpoint", "")
        pool_role = (
            RoleType.ENCODER
            if (role == RoleType.ENCODER_DECODER and self._combined_ed)
            else role
        )
        pool = self._pools.get(pool_role)
        if pool is None:
            logger.warning(
                "DiffusionServer transfer: unsupported role in register: %s", role
            )
            return

        endpoint_to_idx = {ep: i for i, ep in enumerate(pool.endpoints)}
        peers = pool.peers

        idx = endpoint_to_idx.get(work_endpoint)
        if idx is None:
            # Fail loudly: without a URL match, the control plane (work PUSH)
            # and data plane (RDMA dest) would drift silently.
            logger.error(
                "DiffusionServer transfer: register for role=%s with unknown "
                "work_endpoint=%r (known=%s); dropping registration",
                role.value,
                work_endpoint,
                list(endpoint_to_idx.keys()),
            )
            return

        info = {
            "session_id": msg.get("session_id", ""),
            "pool_ptr": msg.get("pool_ptr", 0),
            "pool_size": msg.get("pool_size", 0),
            "work_endpoint": work_endpoint,
        }
        prealloc = msg.get("preallocated_slots", [])
        info["free_preallocated_slots"] = list(prealloc)
        peers[idx] = info
        if role == RoleType.DENOISER and self._glm_distributed_state is not None:
            self._glm_distributed_state.denoiser_worker_available[idx] = True

        logger.info(
            "DiffusionServer transfer: registered %s[%d] work_endpoint=%s "
            "session=%s pool_ptr=%#x prealloc=%d",
            role,
            idx,
            work_endpoint,
            info["session_id"],
            info["pool_ptr"],
            len(prealloc),
        )

    def _handle_transfer_staged(self, msg: dict, role: RoleType) -> None:
        request_id = msg["request_id"]
        assignments = self._assignments.get(request_id, {})
        record = self._tracker.get(request_id)
        if (
            role not in assignments
            or record is None
            or record.state != self._pools[role].running
        ):
            # Ignore late results after timeout/failure, without returning a slot twice.
            return
        old_transfer = self._transfer_state.get(request_id)
        if old_transfer is not None:
            self._recycle_prealloc_slot(old_transfer, role)
        next_role = self._role_order[self._role_order.index(role) + 1]
        if role == RoleType.PROMPT_ENCODER and not msg.get("scalar_fields", {}).get(
            "image_path"
        ):
            next_role = RoleType.DENOISER

        p2p = _TransferRequestState(
            sender_role=role,
            receiver_role=next_role,
            data_size=msg.get("data_size", 0),
            manifest=msg.get("manifest", {}),
            scalar_fields=msg.get("scalar_fields", {}),
            sender_instance=assignments[role],
        )
        self._transfer_state[request_id] = p2p

        # The sender retains its slot until the transfer completes.
        self._tracker.transition(request_id, self._pools[role].done)
        self._tracker.transition(request_id, self._pools[next_role].waiting)
        self._pools[next_role].queue.append(
            _RoleTTAEntry(request_id=request_id, transfer_state=p2p)
        )

    def _try_fast_path_push(
        self,
        request_id: str,
        p2p: _TransferRequestState,
        receiver_peer_info: dict,
        sender_pushes: list,
        receiver_role_label: str,
        receiver_idx: int,
    ) -> bool:
        """Try to dispatch via a pre-allocated receive slot (fast path).

        If the receiver already registered a free prealloc slot large enough
        for this transfer, claim it and send a ``TransferPushMsg`` directly
        to the sender so RDMA can start immediately. Returns True when the
        fast path is used; False when the caller must fall back to the
        round-trip alloc path.
        """
        free_slots = receiver_peer_info.get("free_preallocated_slots", [])
        if not (free_slots and free_slots[0].get("size", 0) >= p2p.data_size):
            return False

        slot_info = free_slots.pop(0)
        p2p.receiver_session_id = receiver_peer_info.get("session_id", "")
        p2p.receiver_pool_ptr = receiver_peer_info.get("pool_ptr", 0)
        p2p.receiver_slot_offset = slot_info["offset"]
        p2p.prealloc_slot_id = slot_info.get("slot_id")

        push_msg = TransferPushMsg(
            request_id=request_id,
            dest_session_id=p2p.receiver_session_id,
            dest_addr=slot_info["addr"],
            transfer_size=p2p.data_size,
        )
        sender_pushes[p2p.sender_instance].send_multipart(encode_transfer_msg(push_msg))
        logger.debug(
            "DiffusionServer transfer: fast-path push to %s[%d] for %s "
            "(prealloc slot %s, %d bytes)",
            receiver_role_label,
            receiver_idx,
            request_id,
            slot_info.get("slot_id"),
            p2p.data_size,
        )
        return True

    def _send_slow_path_alloc(
        self,
        request_id: str,
        p2p: _TransferRequestState,
        receiver_pushes: list,
        receiver_idx: int,
        source_role: str,
    ) -> None:
        """Ask the receiver to allocate a slot (slow path).

        Used when the receiver has no free prealloc slot large enough. The
        receiver will respond with ``transfer_allocated``; see
        :meth:`_handle_transfer_allocated`.
        """
        alloc_msg = TransferAllocMsg(
            request_id=request_id,
            data_size=p2p.data_size,
            source_role=source_role,
        )
        receiver_pushes[receiver_idx].send_multipart(encode_transfer_msg(alloc_msg))

    def _transfer_dispatch_to_receiver(
        self,
        request_id: str,
        p2p: _TransferRequestState,
        receiver_idx: int,
        role: RoleType,
    ) -> None:
        pool = self._pools[role]
        pool.free_slots[receiver_idx] -= 1
        self._assignments.setdefault(request_id, {})[role] = receiver_idx
        p2p.receiver_role = role
        p2p.receiver_instance = receiver_idx
        instance = (
            {f"{role.value}_instance": receiver_idx}
            if role in (RoleType.DENOISER, RoleType.DECODER)
            else {}
        )
        self._tracker.transition(request_id, pool.running, **instance)
        peer_info = pool.peers.get(receiver_idx, {})
        if not self._try_fast_path_push(
            request_id=request_id,
            p2p=p2p,
            receiver_peer_info=peer_info,
            sender_pushes=self._pools[p2p.sender_role].pushes,
            receiver_role_label=role.value,
            receiver_idx=receiver_idx,
        ):
            self._send_slow_path_alloc(
                request_id=request_id,
                p2p=p2p,
                receiver_pushes=pool.pushes,
                receiver_idx=receiver_idx,
                source_role=p2p.sender_role.value,
            )

    def _handle_transfer_allocated(self, msg: dict, role: RoleType) -> None:
        request_id = msg["request_id"]
        p2p = self._transfer_state.get(request_id)
        if p2p is None or role != p2p.receiver_role:
            logger.warning(
                "DiffusionServer transfer: no state for allocated %s", request_id
            )
            return

        p2p.receiver_session_id = msg.get("session_id", "")
        p2p.receiver_pool_ptr = msg.get("pool_ptr", 0)
        p2p.receiver_slot_offset = msg.get("slot_offset", 0)

        dest_addr = p2p.receiver_pool_ptr + p2p.receiver_slot_offset
        push_msg = TransferPushMsg(
            request_id=request_id,
            dest_session_id=p2p.receiver_session_id,
            dest_addr=dest_addr,
            transfer_size=p2p.data_size,
        )

        self._pools[p2p.sender_role].pushes[p2p.sender_instance].send_multipart(
            encode_transfer_msg(push_msg)
        )

    def _handle_transfer_pushed(self, msg: dict, role: RoleType) -> None:
        request_id = msg["request_id"]
        logger.debug("DiffusionServer transfer: pushed %s", request_id)
        p2p = self._transfer_state.get(request_id)
        if p2p is None or role != p2p.sender_role:
            logger.warning(
                "DiffusionServer transfer: no state for pushed %s", request_id
            )
            return

        if role not in self._assignments.get(request_id, {}):
            return

        self._release_assignment(request_id, p2p.sender_role)

        scalar_fields = dict(p2p.scalar_fields) if p2p.scalar_fields else {}
        if p2p.prealloc_slot_id is not None:
            scalar_fields["_prealloc_slot_id"] = p2p.prealloc_slot_id
        ready_msg = TransferReadyMsg(
            request_id=request_id,
            manifest=p2p.manifest,
            slot_offset=p2p.receiver_slot_offset,
            scalar_fields=scalar_fields,
        )

        self._pools[p2p.receiver_role].pushes[p2p.receiver_instance].send_multipart(
            encode_transfer_msg(ready_msg)
        )

        logger.debug(
            "DiffusionServer transfer: notified receiver for %s (data ready)",
            request_id,
        )

    def _recycle_prealloc_slot(
        self, p2p: _TransferRequestState, role: RoleType
    ) -> None:
        if p2p is None or p2p.prealloc_slot_id is None:
            return
        if role not in self._pools:
            return
        peer_info = self._pools[role].peers.get(p2p.receiver_instance, {})
        free_list = peer_info.get("free_preallocated_slots", [])
        free_list.append(
            {
                "offset": p2p.receiver_slot_offset,
                "size": p2p.data_size,
                "slot_id": p2p.prealloc_slot_id,
                "addr": p2p.receiver_pool_ptr + p2p.receiver_slot_offset,
            }
        )
        p2p.prealloc_slot_id = None

    def _handle_transfer_done(self, msg: dict, role: RoleType) -> None:
        request_id = msg.get("request_id", "")
        logger.debug(
            "DiffusionServer transfer: done %s role=%s",
            request_id,
            role.value,
        )
        error = msg.get("error")
        p2p = self._transfer_state.get(request_id)

        if role == RoleType.IMAGE_ENCODER and error:
            self._recycle_prealloc_slot(p2p, role)
            self._complete_with_error(request_id, f"Image encoder error: {error}")
            return

        if role == RoleType.DENOISER:
            record = self._tracker.get(request_id)

            if p2p is not None:
                self._recycle_prealloc_slot(p2p, RoleType.DENOISER)

            if error:
                self._complete_with_error(request_id, f"Denoiser error: {error}")
                return

            try:
                self._tracker.transition(request_id, RequestState.DENOISING_DONE)
            except ValueError:
                pass

            if p2p is not None and msg.get("staged_for_decoder"):
                # Denoiser slot freed later in _handle_transfer_pushed
                p2p.data_size = msg.get("data_size", 0)
                p2p.manifest = msg.get("manifest", {})
                p2p.scalar_fields = msg.get("scalar_fields", {})
                p2p.sender_instance = record.denoiser_instance if record else 0
                p2p.sender_role = RoleType.DENOISER
                p2p.receiver_role = RoleType.DECODER

                try:
                    self._tracker.transition(request_id, RequestState.DECODER_WAITING)
                except ValueError:
                    pass
                self._decoder_tta.append(
                    _RoleTTAEntry(request_id=request_id, transfer_state=p2p)
                )
            else:
                self._release_assignment(request_id, role)

        elif role == RoleType.DECODER:
            if p2p is not None:
                self._recycle_prealloc_slot(p2p, RoleType.DECODER)

            record = self._tracker.get(request_id)
            self._release_assignment(request_id, role)

            if error:
                self._complete_with_error(request_id, f"Decoder error: {error}")
            else:
                try:
                    self._tracker.transition(request_id, RequestState.DONE)
                except ValueError:
                    pass

                self._transfer_return_to_client_from_msg(request_id, msg)

            self._transfer_state.pop(request_id, None)
            self._assignments.pop(request_id, None)

    def _transfer_return_to_client_from_msg(self, request_id: str, msg: dict) -> None:
        with self._lock:
            client_identity = self._pending.pop(request_id, None)

        if client_identity is None:
            self._tracker.remove(request_id)
            return

        output_batch = OutputBatch(error=msg.get("error"))

        try:
            self._frontend.send_multipart(
                [client_identity, b"", encode_message(output_batch)]
            )
        except zmq.ZMQError as e:
            logger.error(
                "DiffusionServer transfer: failed to send result for %s: %s",
                request_id,
                e,
            )
        self._tracker.remove(request_id)

    def get_stats(self) -> dict:
        with self._lock:
            pending_count = len(self._pending)
        stats = {
            "role": "diffusion_server",
            "combined_encoder_decoder": self._combined_ed,
            "num_encoders": self._num_encoders,
            "num_denoisers": self._num_denoisers,
            "num_decoders": self._num_decoders,
            "worker_pools": {
                role.value: {
                    "instances": len(pool.endpoints),
                    "free_slots": list(pool.free_slots),
                    "queue_depth": len(pool.queue),
                    "registered_peers": len(pool.peers),
                }
                for role, pool in self._pools.items()
            },
            "pending_requests": pending_count,
            "dispatch_policy": type(self._dispatcher.encoder_policy).__name__,
            "encoder_free_slots": list(self._encoder_free_slots),
            "denoiser_free_slots": list(self._denoiser_free_slots),
            "decoder_free_slots": list(self._decoder_free_slots),
            "encoder_tta_depth": len(self._encoder_tta),
            "denoiser_tta_depth": len(self._denoiser_tta),
            "decoder_tta_depth": len(self._decoder_tta),
            "transfer_active_transfers": len(self._transfer_state),
            "encoder_peers": len(self._encoder_peers),
            "denoiser_peers": len(self._denoiser_peers),
            "decoder_peers": len(self._decoder_peers),
            "tracker": self._tracker.snapshot(),
        }
        if self._glm_distributed_state is not None:
            state = self._glm_distributed_state
            stats.update(
                {
                    "glm_ar_queue_depth": len(state.pending_ar_requests),
                    "glm_ar_in_flight": state.active_ar_batch is not None,
                    "glm_denoiser_queue_depth": len(state.pending_denoiser_requests),
                    "glm_denoiser_worker_available": list(
                        state.denoiser_worker_available
                    ),
                }
            )
        return stats
