"""
gRPC Encoder Server for SGLang EPD (Encode-Prefill-Decode) mode.

This server provides gRPC-based encoding for multimodal inputs.

Usage:
    python -m sglang.launch_server --model-path <model> --encoder-only --grpc-mode
"""

import asyncio
import contextlib
import logging
import multiprocessing as mp
import traceback
from concurrent import futures
from http import HTTPStatus
from typing import List, Optional

import grpc
import zmq
import zmq.asyncio
from grpc_health.v1 import health_pb2, health_pb2_grpc
from grpc_reflection.v1alpha import reflection

from sglang.encoder.v1 import encoder_pb2, encoder_pb2_grpc
from sglang.srt.arg_groups.model_override_base import resolving_view
from sglang.srt.disaggregation.encoder.runtime import (
    _stop_worker_processes,
    validate_encode_request,
)
from sglang.srt.disaggregation.encoder.server import (
    MMEncoder,
    await_task_completion_on_cancel,
    launch_encoder,
)
from sglang.srt.disaggregation.encoder.wire import async_sock_send
from sglang.srt.multimodal.modality import Modality
from sglang.srt.runtime_context import (
    get_disagg,
    get_parallel,
    get_serving,
    publish,
)
from sglang.srt.server_args import PortArgs, ServerArgs
from sglang.srt.utils import random_uuid
from sglang.srt.utils.network import NetworkAddress, get_zmq_socket

logger = logging.getLogger(__name__)
SGLangEncoderServicer = encoder_pb2_grpc.SglangEncoderServicer
add_SGLangEncoderServicer_to_server = (
    encoder_pb2_grpc.add_SglangEncoderServicer_to_server
)


class EncoderHealthServicer(health_pb2_grpc.HealthServicer):
    """
    Standard gRPC health check service for encoder server.
    Implements grpc.health.v1.Health for Kubernetes probes.
    """

    def __init__(self):
        self._serving = False

    def set_serving(self):
        self._serving = True

    def set_not_serving(self):
        self._serving = False

    async def Check(self, request, context) -> health_pb2.HealthCheckResponse:
        if self._serving:
            return health_pb2.HealthCheckResponse(
                status=health_pb2.HealthCheckResponse.SERVING
            )
        return health_pb2.HealthCheckResponse(
            status=health_pb2.HealthCheckResponse.NOT_SERVING
        )

    async def Watch(self, request, context):
        yield await self.Check(request, context)


class SGLangEncoderServer(SGLangEncoderServicer):
    """
    gRPC service implementation for SGLang encoder.
    """

    def __init__(
        self,
        encoder: MMEncoder,
        send_sockets: List[zmq.Socket],
    ):
        self.encoder = encoder
        self.send_sockets = send_sockets

    async def _dispatch_encode(self, request_dict: dict):
        for socket in self.send_sockets:
            await async_sock_send(socket, request_dict)
        return await self.encoder.encode_request(request_dict, Modality.IMAGE)

    async def Encode(
        self, request: encoder_pb2.EncodeRequest, context
    ) -> encoder_pb2.EncodeResponse:
        if get_disagg().encoder_transfer_backend == "mooncake":
            context.set_code(grpc.StatusCode.UNIMPLEMENTED)
            context.set_details(
                "gRPC encoder server does not support encoder_transfer_backend='mooncake'; "
                "use the HTTP encoder server for Mooncake disaggregation."
            )
            return encoder_pb2.EncodeResponse()
        try:
            request_dict = {
                "mm_items": list(request.mm_items),
                "modality": Modality.IMAGE.name,
                "req_id": request.req_id,
                "num_parts": request.num_parts,
                "part_idx": request.part_idx,
            }
            if err := validate_encode_request(request_dict):
                context.set_code(grpc.StatusCode.INVALID_ARGUMENT)
                context.set_details(err)
                return encoder_pb2.EncodeResponse()

            # gRPC encode is image-only; the request follows the configured
            # cache and transfer backend. Keep TP dispatch and rank-0 collective
            # launch order identical when gRPC handlers run concurrently.
            async with self.encoder.encode_dispatch_lock:
                encode_task = asyncio.create_task(self._dispatch_encode(request_dict))
                result = await await_task_completion_on_cancel(
                    encode_task, f"Encoder request {request.req_id}"
                )
                (
                    nbytes,
                    embedding_len,
                    embedding_dim,
                    error_msg,
                    error_code,
                ) = result
            if error_msg is not None:
                await self.encoder.release_request(request.req_id)
                context.set_code(
                    grpc.StatusCode.INVALID_ARGUMENT
                    if error_code == HTTPStatus.BAD_REQUEST
                    else grpc.StatusCode.INTERNAL
                )
                context.set_details(error_msg)
                return encoder_pb2.EncodeResponse()

            if get_disagg().encoder_transfer_backend == "mooncake":
                return encoder_pb2.EncodeResponse(
                    embedding_size=nbytes,
                    embedding_len=embedding_len,
                    embedding_dim=embedding_dim,
                )
            elif get_disagg().encoder_transfer_backend == "zmq_to_scheduler":
                embedding_ports = list(request.embedding_port)
                logger.info(f"embedding_port = {embedding_ports}")
                if not embedding_ports:
                    await self.encoder.send_with_url(req_id=request.req_id)
                else:
                    await self.encoder.send_to_host_ports(
                        request.req_id, request.prefill_host, embedding_ports
                    )
                    await self.encoder.release_request(request.req_id)
                return encoder_pb2.EncodeResponse()
            elif get_disagg().encoder_transfer_backend == "zmq_to_tokenizer":
                if not request.embedding_port:
                    await self.encoder.release_request(request.req_id)
                    context.set_code(grpc.StatusCode.INVALID_ARGUMENT)
                    context.set_details("embedding_port is required")
                    return encoder_pb2.EncodeResponse()
                sent = await self.encoder.send_to_host_ports(
                    request.req_id,
                    request.prefill_host,
                    [request.embedding_port[0]],
                )
                if not sent:
                    context.set_code(grpc.StatusCode.INTERNAL)
                    context.set_details(
                        f"no staged embedding for req_id={request.req_id}"
                    )
                    return encoder_pb2.EncodeResponse()
                await self.encoder.release_request(request.req_id)
                return encoder_pb2.EncodeResponse()

            return encoder_pb2.EncodeResponse()

        except asyncio.CancelledError:
            try:
                await asyncio.shield(self.encoder.release_request(request.req_id))
            except Exception:
                logger.exception(
                    "Failed to release cancelled encoder request %s", request.req_id
                )
            raise
        except Exception as e:
            logger.error(f"Encode error: {e}")
            traceback.print_exc()
            await self.encoder.release_request(request.req_id)
            context.set_code(grpc.StatusCode.INTERNAL)
            context.set_details(str(e))
            return encoder_pb2.EncodeResponse()

    async def Send(
        self, request: encoder_pb2.SendRequest, context
    ) -> encoder_pb2.SendResponse:
        try:
            sent = await self.encoder.send(
                req_id=request.req_id,
                prefill_host=request.prefill_host,
                embedding_port=request.embedding_port,
                session_id=request.session_id if request.session_id else None,
                buffer_address=(
                    request.buffer_address if request.buffer_address else None
                ),
            )
            if not sent:
                context.set_code(grpc.StatusCode.INTERNAL)
                context.set_details(f"no staged embedding for req_id={request.req_id}")
                return encoder_pb2.SendResponse()
            await self.encoder.release_request(request.req_id)
            return encoder_pb2.SendResponse()

        except asyncio.CancelledError:
            try:
                await asyncio.shield(self.encoder.release_request(request.req_id))
            except Exception:
                logger.exception(
                    "Failed to release cancelled encoder request %s", request.req_id
                )
            raise
        except Exception as e:
            logger.error(f"Send error: {e}")
            traceback.print_exc()
            await self.encoder.release_request(request.req_id)
            context.set_code(grpc.StatusCode.INTERNAL)
            context.set_details(str(e))
            return encoder_pb2.SendResponse()

    async def SchedulerReceiveUrl(
        self, request: encoder_pb2.SchedulerReceiveUrlRequest, context
    ) -> encoder_pb2.SchedulerReceiveUrlResponse:
        try:
            await self.encoder.register_embedding_destinations(
                request.req_id,
                request.receive_count,
                [request.receive_url],
            )
            return encoder_pb2.SchedulerReceiveUrlResponse()

        except Exception as e:
            logger.error(f"SchedulerReceiveUrl error: {e}")
            traceback.print_exc()
            context.set_code(grpc.StatusCode.INTERNAL)
            context.set_details(str(e))
            return encoder_pb2.SchedulerReceiveUrlResponse()


async def serve_grpc_encoder(server_args: ServerArgs):
    from sglang.srt.mem_cache.storage.mooncake_store.segment_donor import (
        maybe_launch_mm_dram_donor_async,
    )

    if resolving_view(server_args).encoder_transfer_backend == "mooncake":
        raise ValueError(
            "gRPC encoder server does not support encoder_transfer_backend='mooncake'; "
            "use the HTTP encoder server for Mooncake disaggregation."
        )
    publish(server_args, role="encoder")
    async with maybe_launch_mm_dram_donor_async(server_args):
        ctx = mp.get_context("spawn")
        zmq_ctx = zmq.asyncio.Context(10)
        ipc_path_prefix = random_uuid()
        port_args = PortArgs.init_new(server_args)

        if get_parallel().dist_init_addr:
            na = NetworkAddress.parse(get_parallel().dist_init_addr)
            dist_init_method = na.to_tcp()
        else:
            dist_init_method = NetworkAddress(
                get_serving().host or "127.0.0.1", port_args.nccl_port
            ).to_tcp()

        send_sockets: List[zmq.Socket] = []
        tp_processes: List[mp.Process] = []
        encoder: Optional[MMEncoder] = None
        executor = futures.ThreadPoolExecutor(max_workers=10)
        server = None
        health_servicer: Optional[EncoderHealthServicer] = None
        try:
            for rank in range(1, get_parallel().tp_size):
                schedule_path = f"ipc:///tmp/{ipc_path_prefix}_schedule_{rank}"
                send_sockets.append(
                    get_zmq_socket(zmq_ctx, zmq.PUSH, schedule_path, bind=False)
                )
                proc = ctx.Process(
                    target=launch_encoder,
                    args=(server_args, schedule_path, dist_init_method, rank),
                    daemon=True,
                )
                proc.start()
                tp_processes.append(proc)

            encoder = MMEncoder(server_args, dist_init_method=dist_init_method)

            server = grpc.aio.server(
                executor,
                options=[
                    ("grpc.max_send_message_length", 1024 * 1024 * 256),
                    ("grpc.max_receive_message_length", 1024 * 1024 * 256),
                ],
            )

            health_servicer = EncoderHealthServicer()
            health_pb2_grpc.add_HealthServicer_to_server(health_servicer, server)

            encoder_servicer = SGLangEncoderServer(
                encoder=encoder,
                send_sockets=send_sockets,
            )
            add_SGLangEncoderServicer_to_server(encoder_servicer, server)

            SERVICE_NAMES = (
                encoder_pb2.DESCRIPTOR.services_by_name["SglangEncoder"].full_name,
                "grpc.health.v1.Health",
                reflection.SERVICE_NAME,
            )
            reflection.enable_server_reflection(SERVICE_NAMES, server)

            listen_addr = NetworkAddress(
                get_serving().host, get_serving().port
            ).to_host_port_str()
            server.add_insecure_port(listen_addr)

            await server.start()
            logger.info(f"gRPC encoder server listening on {listen_addr}")

            health_servicer.set_serving()

            try:
                await server.wait_for_termination()
            except (KeyboardInterrupt, asyncio.CancelledError):
                logger.info("Shutting down gRPC encoder server...")
        finally:
            if health_servicer is not None:
                health_servicer.set_not_serving()
            if server is not None:
                with contextlib.suppress(Exception):
                    await server.stop(grace=5)
            for sock in send_sockets:
                with contextlib.suppress(Exception):
                    sock.close(linger=0)
            await asyncio.to_thread(_stop_worker_processes, tp_processes)
            if encoder is not None:
                await asyncio.to_thread(encoder.close)
            with contextlib.suppress(Exception):
                zmq_ctx.destroy(linger=0)
            executor.shutdown(wait=False, cancel_futures=True)
