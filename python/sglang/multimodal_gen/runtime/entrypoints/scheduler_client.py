import asyncio
import itertools
import math
import time
import zlib
from typing import Any, Callable, Optional

import zmq
import zmq.asyncio

from sglang.multimodal_gen.runtime.disaggregation.transport.request import (
    decode_local_reply,
    decode_message,
    encode_message,
    local_types,
)
from sglang.multimodal_gen.runtime.entrypoints.control_requests import (
    AutoResidencyReq,
    ListLorasReq,
    MergeLoraWeightsReq,
    ReleaseRealtimeSessionReq,
    SetLoraReq,
    ShutdownReq,
    StartProfileReq,
    StopProfileReq,
    UnmergeLoraWeightsReq,
)
from sglang.multimodal_gen.runtime.entrypoints.post_training.io_struct import (
    GetWeightsChecksumReqInput,
    ReleaseMemoryOccupationReqInput,
    ResumeMemoryOccupationReqInput,
    UpdateWeightFromDiskReqInput,
    UpdateWeightFromTensorCheckerReqInput,
    UpdateWeightFromTensorReqInput,
)
from sglang.multimodal_gen.runtime.ipc.array import (
    array_ipc_request,
    is_local_endpoint,
    materialize_file_refs,
)
from sglang.multimodal_gen.runtime.ipc.cuda import (
    materialize_cuda_refs,
    release_retained_producer_tensors,
    spill_cuda_tensors,
)
from sglang.multimodal_gen.runtime.managers.memory_managers.residency.types import (
    PLACEMENT_STATUS_ADJUSTED,
    PLACEMENT_STATUS_ROLLBACK_FAILED,
    PLACEMENT_STATUS_ROLLED_BACK,
    PLACEMENT_STATUS_VALIDATED,
)
from sglang.multimodal_gen.runtime.observability.request_logger import (
    DiffusionRequestLogger,
)
from sglang.multimodal_gen.runtime.pipelines_core import Req
from sglang.multimodal_gen.runtime.pipelines_core.schedule_batch import OutputBatch
from sglang.multimodal_gen.runtime.server_args import (
    MAX_SCHEDULER_RPC_TIMEOUT_S,
    ServerArgs,
)
from sglang.multimodal_gen.runtime.utils.device_errors import (
    is_unrecoverable_device_error,
)
from sglang.multimodal_gen.runtime.utils.logging_utils import init_logger

logger = init_logger(__name__)

# Control ops mutate replica state (weights, LoRA, memory, shutdown), so with
# DP they reach every replica unless a fatal device error aborts the fan-out.
_CONTROL_REQ_TYPES = (
    AutoResidencyReq,
    StartProfileReq,
    StopProfileReq,
    SetLoraReq,
    MergeLoraWeightsReq,
    UnmergeLoraWeightsReq,
    ListLorasReq,
    ShutdownReq,
    UpdateWeightFromDiskReqInput,
    UpdateWeightFromTensorReqInput,
    UpdateWeightFromTensorCheckerReqInput,
    GetWeightsChecksumReqInput,
    ReleaseMemoryOccupationReqInput,
    ResumeMemoryOccupationReqInput,
)


def local_types_for_server(server_args):
    from sglang.multimodal_gen.runtime.entrypoints.openai.utils import (
        resolve_sampling_params_cls,
    )

    if not vars(server_args).get("model_path"):
        return local_types()
    return local_types(resolve_sampling_params_cls(server_args))


def _load_stage_result(payload: bytes) -> OutputBatch:
    from sglang.multimodal_gen.runtime.disaggregation.deployment.payload import (
        load_reply,
    )

    reply = load_reply(payload)
    if not isinstance(reply, OutputBatch):
        raise ValueError("Invalid deployment scheduler reply")
    return reply


def _connect_scheduler(socket, endpoint, server_args):
    if getattr(server_args, "stage_deployment", None):
        from sglang.srt.utils.network import zmq_connect

        zmq_connect(socket, endpoint)
    else:
        socket.connect(endpoint)


def _configure_recv_timeout(socket: Any, timeout_ms: int | None) -> None:
    if timeout_ms is None:
        return
    max_timeout_ms = MAX_SCHEDULER_RPC_TIMEOUT_S * 1000
    if (
        not isinstance(timeout_ms, int)
        or isinstance(timeout_ms, bool)
        or not 0 < timeout_ms <= max_timeout_ms
    ):
        raise ValueError(
            f"timeout_ms must be None or an integer between 1 and {max_timeout_ms}"
        )
    socket.setsockopt(zmq.RCVTIMEO, timeout_ms)


def _resolve_timeout_ms(server_args: ServerArgs, timeout_ms: int | None) -> int | None:
    if timeout_ms is not None:
        return timeout_ms
    timeout_s = server_args.scheduler_rpc_timeout
    return None if timeout_s is None else timeout_s * 1000


async def run_zeromq_broker(server_args: ServerArgs):
    """
    This function runs as a background task in the FastAPI process.
    It listens for TCP requests from offline clients (e.g., DiffGenerator).
    """
    ctx = zmq.asyncio.Context()
    broker_types = local_types_for_server(server_args)
    socket = ctx.socket(zmq.REP)
    broker_endpoint = f"tcp://127.0.0.1:{server_args.broker_port}"
    try:
        socket.bind(broker_endpoint)
        logger.info(f"ZMQ Broker is listening for offline jobs on {broker_endpoint}")
        while True:
            # transport failures must stop the broker so readiness can reject work
            payload = await socket.recv()
            try:
                request_batch = decode_message(payload, broker_types)
                logger.debug("Broker received an offline job from a client.")
                response_batch = await async_scheduler_client.forward(request_batch)
                response = encode_message(response_batch)
            except Exception as e:
                logger.exception("Error in ZMQ Broker request: %s", e)
                response = encode_message({"status": "error", "message": str(e)})
            await socket.send(response)
    finally:
        socket.close(linger=0)
        ctx.destroy(linger=0)


def _session_key(batch: Any) -> str | None:
    """Realtime sessions hold GPU state on one replica, so every request of a
    session must land on the same one."""
    reqs = batch if isinstance(batch, list) else [batch]
    for req in reqs:
        if isinstance(req, ReleaseRealtimeSessionReq):
            return req.session_id
        if isinstance(req, Req) and req.realtime_session_id:
            return req.realtime_session_id
    return None


def _select_replica(batch: Any, dp_size: int, counter: "itertools.count") -> int:
    if dp_size <= 1:
        return 0
    session = _session_key(batch)
    if session is not None:
        return zlib.crc32(session.encode()) % dp_size
    return next(counter) % dp_size


def _is_warmup_batch(batch: Any) -> bool:
    reqs = batch if isinstance(batch, list) else [batch]
    return bool(reqs) and all(isinstance(req, Req) and req.is_warmup for req in reqs)


def _is_fatal_reply(result: Any) -> bool:
    return (
        isinstance(result, OutputBatch)
        and result.error is not None
        and is_unrecoverable_device_error(result.error)
    )


def _merge_fanout_results(results: list[Any]) -> Any:
    """Prefer fatal device errors, then the first error, over successful replies."""
    first_error = None
    for result in results:
        if _is_fatal_reply(result):
            return result
        if isinstance(result, OutputBatch) and result.error:
            if first_error is None:
                first_error = result
    return first_error if first_error is not None else results[0]


def _auto_residency_status(result: Any) -> str | None:
    if not isinstance(result, OutputBatch) or not isinstance(result.output, dict):
        return None
    return result.output.get("status")


def _merge_auto_residency_results(results: list[Any]) -> Any:
    """Preserve the strongest replica-wide auto-residency outcome.

    Replicas plan against their own measured headroom, so one may keep the
    original placement while another adjusts. If any replica changed, the
    orchestrator must still run validation everywhere; if any adjusted replica
    requires full timing validation, preserve ``short_validation=False``.
    Fatal device errors and failed local rollbacks take precedence over all
    other outcomes.
    """
    fatal = next((result for result in results if _is_fatal_reply(result)), None)
    if fatal is not None:
        return fatal

    rollback_failed = next(
        (
            result
            for result in results
            if _auto_residency_status(result) == PLACEMENT_STATUS_ROLLBACK_FAILED
        ),
        None,
    )
    if rollback_failed is not None:
        return rollback_failed

    adjusted_results = [
        result
        for result in results
        if _auto_residency_status(result) == PLACEMENT_STATUS_ADJUSTED
    ]
    if adjusted_results:
        adjusted = next(
            (
                result
                for result in adjusted_results
                if not result.output.get("short_validation")
            ),
            adjusted_results[0],
        )
        replica_errors = [
            result.error
            for result in results
            if isinstance(result, OutputBatch) and result.error is not None
        ]
        if replica_errors:
            logger.warning(
                "Auto residency kept the original placement on %d replica(s): %s",
                len(replica_errors),
                replica_errors[0],
            )
        return adjusted

    rolled_back = next(
        (
            result
            for result in results
            if _auto_residency_status(result) == PLACEMENT_STATUS_ROLLED_BACK
        ),
        None,
    )
    if rolled_back is not None:
        return rolled_back

    unrecoverable_oom = next(
        (
            result
            for result in results
            if isinstance(result, OutputBatch)
            and isinstance(result.output, dict)
            and result.output.get("recovering_from_oom")
        ),
        None,
    )
    if unrecoverable_oom is not None:
        return unrecoverable_oom

    merged = _merge_fanout_results(results)
    if isinstance(merged, OutputBatch) and merged.error is not None:
        return merged

    validated = next(
        (
            result
            for result in results
            if _auto_residency_status(result) == PLACEMENT_STATUS_VALIDATED
        ),
        None,
    )
    return validated if validated is not None else merged


class SchedulerClient:
    """
    A synchronous, singleton client for communicating with the Scheduler service.
    Designed for use in DiffGenerator, where synchronous usage is preferred
    """

    def __init__(self):
        self.context = None
        self.server_args = None
        self.request_logger: Optional[DiffusionRequestLogger] = None
        self._replica_counter = itertools.count()

    def initialize(self, server_args: ServerArgs):
        if self.context is not None and not self.context.closed:
            logger.warning("SchedulerClient is already initialized. Re-initializing.")
            self.close()

        self.server_args = server_args
        self.request_logger = DiffusionRequestLogger.from_server_args(server_args)
        self.context = zmq.Context()

    def forward(
        self,
        batch: Any,
        timeout_ms: int | None = None,
        *,
        replica: int | None = None,
        check_worker_health: Callable[[], None] | None = None,
    ) -> Any:
        """Sends a batch or request to the scheduler and waits for the response.

        `replica` pins an ordinary request to one replica, bypassing the
        round-robin so the counter only advances for real traffic. Control
        requests always reach every replica. An optional health check interrupts
        the wait if an owned worker exits.
        """
        if check_worker_health is None:
            return self._forward_routed(batch, timeout_ms, replica)
        return self._forward_routed(
            batch, timeout_ms, replica, check_worker_health=check_worker_health
        )

    def _forward_one(
        self,
        endpoint: str,
        batch: Any,
        timeout_ms: int | None,
        *,
        check_worker_health: Callable[[], None] | None = None,
    ) -> Any:
        socket = self.context.socket(zmq.REQ)
        try:
            socket.setsockopt(zmq.LINGER, 0)
            effective_timeout = _resolve_timeout_ms(self.server_args, timeout_ms)
            _configure_recv_timeout(socket, effective_timeout)
            with array_ipc_request(endpoint) as identity:
                if identity is not None:
                    socket.setsockopt(zmq.IDENTITY, identity)
                _connect_scheduler(socket, endpoint, self.server_args)
                socket.send(encode_message(_prepare_local_payload(endpoint, batch)))
                if check_worker_health is not None:
                    # Poll so an owned worker's exit can interrupt an otherwise
                    # unbounded receive. Keep one deadline across all polls.
                    deadline = (
                        time.monotonic() + effective_timeout / 1000
                        if effective_timeout is not None
                        else None
                    )
                    while True:
                        check_worker_health()
                        poll_timeout_ms = 1000
                        if deadline is not None:
                            remaining_ms = math.ceil(
                                (deadline - time.monotonic()) * 1000
                            )
                            if remaining_ms <= 0:
                                raise zmq.Again()
                            poll_timeout_ms = min(poll_timeout_ms, remaining_ms)
                        if socket.poll(poll_timeout_ms, zmq.POLLIN):
                            break
                if getattr(self.server_args, "stage_deployment", None):
                    output_batch = _load_stage_result(socket.recv())
                else:
                    output_batch = decode_local_reply(socket.recv())
                _materialize_output_batch_file_refs(output_batch)
                _materialize_local_cuda_refs(endpoint, output_batch)
                return output_batch
        except zmq.error.Again:
            logger.error("Timeout waiting for response from %s.", endpoint)
            raise TimeoutError("Scheduler did not respond in time.")
        finally:
            socket.close()

    def _forward_routed(
        self,
        batch: Any,
        timeout_ms: int | None,
        replica: int | None = None,
        *,
        check_worker_health: Callable[[], None] | None = None,
    ) -> Any:
        self.request_logger.log_received_request(batch)
        endpoints = self.server_args.scheduler_endpoints
        forward_kwargs = (
            {"check_worker_health": check_worker_health}
            if check_worker_health is not None
            else {}
        )
        if isinstance(batch, _CONTROL_REQ_TYPES) or (
            replica is None and _is_warmup_batch(batch)
        ):
            results = []
            for ep in endpoints:
                reply = self._forward_one(ep, batch, timeout_ms, **forward_kwargs)
                results.append(reply)
                if _is_fatal_reply(reply):
                    break
            output_batch = (
                _merge_auto_residency_results(results)
                if isinstance(batch, AutoResidencyReq)
                else _merge_fanout_results(results)
            )
        else:
            if replica is None:
                replica = _select_replica(batch, len(endpoints), self._replica_counter)
            output_batch = self._forward_one(
                endpoints[replica], batch, timeout_ms, **forward_kwargs
            )
        self.request_logger.log_finished_request(batch, output_batch)
        return output_batch

    def ping(self) -> bool:
        """
        Checks if the scheduler server is alive using a temporary socket.
        """
        if self.context is None or self.context.closed:
            logger.error("Cannot ping: client is not initialized.")
            return False

        for endpoint in self.server_args.scheduler_endpoints:
            ping_socket = self.context.socket(zmq.REQ)
            ping_socket.setsockopt(zmq.LINGER, 0)
            ping_socket.setsockopt(zmq.RCVTIMEO, 2000)  # 2-second timeout for pings
            try:
                _connect_scheduler(ping_socket, endpoint, self.server_args)
                ping_socket.send(encode_message({"method": "ping"}))
                ping_socket.recv()
            except zmq.error.Again:
                return False
            finally:
                ping_socket.close()
        return True

    def close(self):
        """Terminates the context."""
        if self.context:
            self.context.term()
            self.context = None


class AsyncSchedulerClient:
    """
    An asynchronous, singleton client for communicating with the Scheduler service.
    Designed for use in asynchronous environments like FastAPI entrypoints.

    To support high concurrency, it creates a new REQ socket for each request
    rather than sharing a single one (which would cause ZMQ state errors).
    """

    def __init__(self):
        self.context = None
        self.server_args = None
        self.request_logger: Optional[DiffusionRequestLogger] = None
        self._replica_counter = itertools.count()
        self.failure_reason: str | None = None
        self._pending_requests: set[asyncio.Task] = set()

    def initialize(self, server_args: ServerArgs):
        if self.context is not None and not self.context.closed:
            logger.warning(
                "AsyncSchedulerClient is already initialized. Re-initializing."
            )
            self.close()

        self.server_args = server_args
        self.request_logger = DiffusionRequestLogger.from_server_args(server_args)
        self.context = zmq.asyncio.Context()
        self.failure_reason = None
        logger.debug("AsyncSchedulerClient initialized with zmq.asyncio.Context")

    def mark_failed(self, reason: str) -> None:
        """Stop admitting work and wake callers even without an RPC deadline."""
        if self.failure_reason is None:
            self.failure_reason = reason
            for task in self._pending_requests:
                task.cancel()

    async def forward(
        self, batch: Any, timeout_ms: int | None = None, *, replica: int | None = None
    ) -> Any:
        """Sends a batch or request to the scheduler and waits for the response.

        `replica` pins an ordinary request to one replica, bypassing the
        round-robin so the counter only advances for real traffic. Control
        requests always reach every replica.
        """
        self.request_logger.log_received_request(batch)
        if self.context is None:
            raise RuntimeError(
                "AsyncSchedulerClient is not initialized. Call initialize() first."
            )

        endpoints = self.server_args.scheduler_endpoints
        if isinstance(batch, _CONTROL_REQ_TYPES) or (
            replica is None and _is_warmup_batch(batch)
        ):
            results = []
            for ep in endpoints:
                reply = await self._forward_one(ep, batch, timeout_ms)
                results.append(reply)
                if _is_fatal_reply(reply):
                    break
            output_batch = (
                _merge_auto_residency_results(results)
                if isinstance(batch, AutoResidencyReq)
                else _merge_fanout_results(results)
            )
        else:
            if replica is None:
                replica = _select_replica(batch, len(endpoints), self._replica_counter)
            output_batch = await self._forward_one(
                endpoints[replica], batch, timeout_ms
            )
        self.request_logger.log_finished_request(batch, output_batch)
        if isinstance(output_batch, OutputBatch) and output_batch.fatal_error:
            self.mark_failed(output_batch.fatal_error)
        return output_batch

    async def _forward_one(
        self, endpoint: str, batch: Any, timeout_ms: int | None
    ) -> Any:
        if self.failure_reason is not None:
            raise RuntimeError(self.failure_reason)
        # a temporary REQ socket per request keeps concurrent requests from
        # interleaving on one socket's strict send/recv alternation
        socket = self.context.socket(zmq.REQ)
        task = asyncio.current_task()
        self._pending_requests.add(task)
        try:
            socket.setsockopt(zmq.LINGER, 0)
            effective_timeout = _resolve_timeout_ms(self.server_args, timeout_ms)
            _configure_recv_timeout(socket, effective_timeout)
            with array_ipc_request(endpoint) as identity:
                if identity is not None:
                    socket.setsockopt(zmq.IDENTITY, identity)
                _connect_scheduler(socket, endpoint, self.server_args)
                await socket.send(
                    encode_message(_prepare_local_payload(endpoint, batch))
                )
                payload = await socket.recv()
                output_batch = (
                    _load_stage_result(payload)
                    if getattr(self.server_args, "stage_deployment", None)
                    else decode_local_reply(payload)
                )
                _materialize_output_batch_file_refs(output_batch)
                _materialize_local_cuda_refs(endpoint, output_batch)
                return output_batch
        except asyncio.CancelledError:
            if self.failure_reason is not None:
                raise RuntimeError(self.failure_reason) from None
            raise
        except zmq.error.Again:
            logger.error("Timeout waiting for response from %s.", endpoint)
            raise TimeoutError("Scheduler did not respond in time.")
        finally:
            self._pending_requests.discard(task)
            socket.close()

    async def ping(self) -> bool:
        """
        Checks if the scheduler server is alive using a temporary socket.
        """
        if self.context is None or self.context.closed:
            logger.error("Cannot ping: client is not initialized.")
            return False

        for endpoint in self.server_args.scheduler_endpoints:
            ping_socket = self.context.socket(zmq.REQ)
            ping_socket.setsockopt(zmq.LINGER, 0)
            ping_socket.setsockopt(zmq.RCVTIMEO, 2000)
            try:
                _connect_scheduler(ping_socket, endpoint, self.server_args)
                await ping_socket.send(encode_message({"method": "ping"}))
                await ping_socket.recv()
            except zmq.error.Again:
                return False
            finally:
                ping_socket.close()
        return True

    def close(self):
        """Closes the socket and terminates the context."""
        if self.context:
            self.context.term()
            self.context = None


# Singleton instances for easy access
async_scheduler_client = AsyncSchedulerClient()
sync_scheduler_client = SchedulerClient()


def _prepare_local_payload(endpoint: str, batch: Any) -> Any:
    if is_local_endpoint(endpoint):
        return spill_cuda_tensors(batch)
    return batch


def _materialize_local_cuda_refs(endpoint: str, output_batch: Any) -> None:
    if is_local_endpoint(endpoint):
        materialize_cuda_refs(output_batch)
        # Request-side IPC retains are no longer needed after the round-trip.
        release_retained_producer_tensors()


def _materialize_output_batch_file_refs(output_batch: Any) -> None:
    if not isinstance(output_batch, OutputBatch):
        return

    start_time = time.perf_counter()
    output_batch.output = materialize_file_refs(output_batch.output)
    if output_batch.metrics is not None:
        output_batch.metrics.record_stage(
            "SchedulerClient.materialize_file_refs",
            time.perf_counter() - start_time,
        )
